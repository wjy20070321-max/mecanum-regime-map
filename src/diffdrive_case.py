#!/usr/bin/env python3
"""Independent differential-drive simulation for Case B.

All outputs are SIMULATED. This module intentionally does not import the
Mecanum implementation. It uses a separate two-wheel plant, one shared sensor
bus, and a different controller/state-update loop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

RPM = 60.0 / (2.0 * math.pi)
RADPS = 1.0 / RPM


@dataclass(frozen=True)
class Params:
    dt: float = 1.0e-3
    control_period: float = 10.0e-3
    sample_period: float = 10.0e-3
    duration: float = 12.0
    primary_time: float = 10.0
    wheel_radius: float = 0.055
    track_width: float = 0.34
    mass: float = 16.0
    yaw_inertia: float = 0.82
    wheel_inertia: float = 0.014
    wheel_damping: float = 0.0022
    drive_gain: float = 0.082
    torque_limit: float = 1.55
    torque_lag: float = 0.020
    traction_stiffness: float = 34.0
    friction: float = 0.62
    body_drag: float = 4.5
    yaw_drag: float = 0.28
    speed_limit_rpm: float = 180.0
    reference_baud: float = 115200.0
    payload_bytes: int = 12
    bits_per_byte: int = 10
    turnaround: float = 0.25e-3
    jitter_max: float = 0.50e-3
    measurement_noise_rpm: float = 0.25
    stale_threshold: float = 60.0e-3
    kp: float = 0.11
    ki: float = 0.38
    sync_gain: float = 0.20
    acceleration_clip: float = 1000.0


@dataclass
class Frame:
    sample_time: float
    arrival_time: float
    wheel: int
    value_rpm: float = 0.0


@dataclass(frozen=True)
class TrialResult:
    controller: str
    seed: int
    demand_ratio: float
    resource_ratio: float
    pose_error: float
    heading_error: float
    sync_rmse: float
    effort: float
    limit_rate: float
    traction_saturation: float
    age_mean: float
    age_p95: float
    bus_utilization: float
    feedback_valid_rate: float
    max_wheel_rpm: float
    diverged: bool


CONTROLLERS = ("FF", "PI", "SYNC_AOI")


def reference_twist(t: float) -> Tuple[float, float]:
    """Return unscaled forward speed [m/s] and yaw rate [rad/s]."""
    if t < 1.0:
        return 0.0, 0.0
    if t < 3.0:
        return 0.35, 0.0
    if t < 5.0:
        return 0.25, 0.45
    if t < 7.0:
        return 0.45, 0.0
    if t < 10.0:
        return 0.30, -0.35
    return 0.0, 0.0


def nominal_wheel_rpm(t: float, scale: float, p: Params) -> np.ndarray:
    v, yaw_rate = reference_twist(t)
    left = scale * (v - 0.5 * p.track_width * yaw_rate)
    right = scale * (v + 0.5 * p.track_width * yaw_rate)
    return np.array([left, right]) / p.wheel_radius * RPM


def base_peak_rpm(p: Params | None = None) -> float:
    p = p or Params()
    times = np.arange(0.0, p.duration, p.control_period)
    return float(max(np.max(np.abs(nominal_wheel_rpm(t, 1.0, p))) for t in times))


def demand_scale(demand_ratio: float, p: Params) -> float:
    if demand_ratio <= 0.0:
        raise ValueError("demand_ratio must be positive")
    return demand_ratio * p.speed_limit_rpm / base_peak_rpm(p)


def _communication_schedule(
    rng: np.random.Generator, resource_ratio: float, p: Params
) -> Tuple[Dict[int, List[Frame]], List[Frame], float]:
    if resource_ratio <= 0.0:
        raise ValueError("resource_ratio must be positive")
    baud = p.reference_baud * resource_ratio
    service = p.payload_bytes * p.bits_per_byte / baud + p.turnaround
    frames_at: Dict[int, List[Frame]] = {}
    frames: List[Frame] = []
    bus_free = 0.0
    count = int(round(p.duration / p.sample_period)) + 1
    for k in range(count):
        sample_time = k * p.sample_period
        sample_step = int(round(sample_time / p.dt))
        for wheel in (0, 1):
            start = max(sample_time, bus_free)
            bus_free = start + service
            arrival = bus_free + rng.uniform(0.0, p.jitter_max)
            frame = Frame(sample_time, arrival, wheel)
            frames.append(frame)
            frames_at.setdefault(sample_step, []).append(frame)
    frames.sort(key=lambda frame: frame.arrival_time)
    offered_utilization = 2.0 * service / p.sample_period
    return frames_at, frames, offered_utilization


def _wrap_angle(value: float) -> float:
    return (value + math.pi) % (2.0 * math.pi) - math.pi


def simulate_trial(
    controller: str,
    demand_ratio: float,
    resource_ratio: float,
    seed: int,
    p: Params | None = None,
) -> TrialResult:
    if controller not in CONTROLLERS:
        raise ValueError(f"unknown controller: {controller}")
    p = p or Params()
    rng = np.random.default_rng(seed)
    scale = demand_scale(demand_ratio, p)

    inertia_factor = rng.uniform(0.90, 1.10, size=2)
    drive_factor = rng.uniform(0.94, 1.06, size=2)
    friction_factor = rng.uniform(0.90, 1.10, size=2)

    frames_at, arrivals, bus_utilization = _communication_schedule(
        rng, resource_ratio, p
    )
    histories: Dict[int, List[Tuple[float, float]]] = {0: [], 1: []}
    arrival_index = 0

    omega = np.zeros(2)
    torque = np.zeros(2)
    integral = np.zeros(2)
    body_speed = 0.0
    yaw_rate = 0.0
    pose = np.zeros(3)
    reference_pose = np.zeros(3)
    command_rpm = np.zeros(2)

    sync_squared = 0.0
    sync_count = 0
    effort = 0.0
    limited = 0
    control_count = 0
    traction_saturated = 0
    step_count = 0
    ages: List[float] = []
    max_wheel_rpm = 0.0
    valid_feedback_count = 0
    pose_at_primary = None
    reference_at_primary = None

    steps = int(round(p.duration / p.dt))
    for step in range(steps):
        t = step * p.dt

        for frame in frames_at.get(step, []):
            measured = omega[frame.wheel] * RPM
            measured += rng.normal(0.0, p.measurement_noise_rpm)
            frame.value_rpm = measured

        while (
            arrival_index < len(arrivals)
            and arrivals[arrival_index].arrival_time <= t + 1.0e-12
        ):
            frame = arrivals[arrival_index]
            arrival_index += 1
            history = histories[frame.wheel]
            history.append((frame.sample_time, frame.value_rpm))
            if len(history) > 2:
                history.pop(0)

        nominal = nominal_wheel_rpm(t, scale, p)
        is_control = step % int(round(p.control_period / p.dt)) == 0
        if is_control:
            control_count += 1
            estimates = np.zeros(2)
            valid = np.zeros(2, dtype=bool)
            for wheel in (0, 1):
                history = histories[wheel]
                if not history:
                    continue
                sample_time, value = history[-1]
                age = t - sample_time
                ages.append(age)
                if age > p.stale_threshold:
                    continue
                estimates[wheel] = value
                valid[wheel] = True
                if controller == "SYNC_AOI" and len(history) == 2:
                    older_time, older_value = history[0]
                    if sample_time > older_time:
                        acceleration = (value - older_value) / (
                            sample_time - older_time
                        )
                        acceleration = float(
                            np.clip(
                                acceleration,
                                -p.acceleration_clip,
                                p.acceleration_clip,
                            )
                        )
                        estimates[wheel] += acceleration * age

            correction = np.zeros(2)
            if controller != "FF":
                error = nominal - estimates
                integral += error * p.control_period * valid
                correction = (p.kp * error + p.ki * integral) * valid
            if controller == "SYNC_AOI" and valid.all():
                active = np.abs(nominal) >= 5.0
                if active.all():
                    ratio = estimates / nominal
                    sync_error = ratio.mean() - ratio
                    correction += (
                        np.sign(nominal)
                        * p.sync_gain
                        * np.abs(nominal)
                        * sync_error
                    )
            if valid.all():
                valid_feedback_count += 1

            raw_command = nominal + correction
            peak = float(np.max(np.abs(raw_command)))
            if peak > p.speed_limit_rpm:
                raw_command *= p.speed_limit_rpm / peak
                limited += 1
            command_rpm = raw_command

            active = np.abs(nominal) >= 5.0
            if active.all():
                actual_ratio = omega * RPM / nominal
                sync_squared += float((actual_ratio[0] - actual_ratio[1]) ** 2)
                sync_count += 1

        target = command_rpm * RADPS
        torque_command = np.clip(
            drive_factor * p.drive_gain * (target - omega),
            -p.torque_limit,
            p.torque_limit,
        )
        torque += p.dt / p.torque_lag * (torque_command - torque)

        ground_velocity = np.array(
            [
                body_speed - 0.5 * p.track_width * yaw_rate,
                body_speed + 0.5 * p.track_width * yaw_rate,
            ]
        )
        slip_velocity = p.wheel_radius * omega - ground_velocity
        normal_force = p.mass * 9.81 / 2.0
        force_limit = p.friction * friction_factor * normal_force
        traction = np.clip(
            p.traction_stiffness * slip_velocity, -force_limit, force_limit
        )
        traction_saturated += int(
            np.any(np.abs(p.traction_stiffness * slip_velocity) >= force_limit)
        )

        disturbance = np.zeros(2)
        if 6.0 <= t < 7.0:
            disturbance[0] = 0.28
        omega_dot = (
            torque
            - p.wheel_damping * omega
            - p.wheel_radius * traction
            - disturbance
        ) / (p.wheel_inertia * inertia_factor)
        omega += p.dt * omega_dot

        body_acceleration = (
            traction.sum() - p.body_drag * body_speed
        ) / p.mass
        yaw_acceleration = (
            0.5 * p.track_width * (traction[1] - traction[0])
            - p.yaw_drag * yaw_rate
        ) / p.yaw_inertia
        body_speed += p.dt * body_acceleration
        yaw_rate += p.dt * yaw_acceleration
        pose += p.dt * np.array(
            [
                body_speed * math.cos(pose[2]),
                body_speed * math.sin(pose[2]),
                yaw_rate,
            ]
        )

        reference_v, reference_yaw = reference_twist(t)
        reference_v *= scale
        reference_yaw *= scale
        reference_pose += p.dt * np.array(
            [
                reference_v * math.cos(reference_pose[2]),
                reference_v * math.sin(reference_pose[2]),
                reference_yaw,
            ]
        )

        effort += float(np.sum(np.abs(torque))) * p.dt
        max_wheel_rpm = max(max_wheel_rpm, float(np.max(np.abs(omega)) * RPM))
        step_count += 1
        if abs(t - p.primary_time) <= 0.5 * p.dt:
            pose_at_primary = pose.copy()
            reference_at_primary = reference_pose.copy()

    if pose_at_primary is None or reference_at_primary is None:
        pose_at_primary = pose
        reference_at_primary = reference_pose
    position_delta = pose_at_primary[:2] - reference_at_primary[:2]
    pose_error = float(np.linalg.norm(position_delta))
    heading_error = abs(
        _wrap_angle(float(pose_at_primary[2] - reference_at_primary[2]))
    )
    finite = np.isfinite(
        [pose_error, heading_error, sync_squared, effort, max_wheel_rpm]
    ).all()
    diverged = bool((not finite) or max_wheel_rpm > 3.0 * p.speed_limit_rpm)
    age_array = np.asarray(ages, dtype=float)
    return TrialResult(
        controller=controller,
        seed=seed,
        demand_ratio=demand_ratio,
        resource_ratio=resource_ratio,
        pose_error=pose_error,
        heading_error=heading_error,
        sync_rmse=math.sqrt(sync_squared / max(1, sync_count)),
        effort=effort,
        limit_rate=limited / max(1, control_count),
        traction_saturation=traction_saturated / max(1, step_count),
        age_mean=float(age_array.mean()) if age_array.size else math.nan,
        age_p95=float(np.percentile(age_array, 95)) if age_array.size else math.nan,
        bus_utilization=bus_utilization,
        feedback_valid_rate=valid_feedback_count / max(1, control_count),
        max_wheel_rpm=max_wheel_rpm,
        diverged=diverged,
    )


if __name__ == "__main__":
    result = simulate_trial("SYNC_AOI", 1.0, 1.0, 20270101)
    print(result)
