"""Control systems quality evaluation module.

This module provides tools for analyzing transient processes
in automatic control systems, including calculation of various quality
metrics and visualization of results using interactive plots.

Main components:
    - ControlBenchmark: Class for comprehensive control system evaluation
    - Quality metrics: overshoot, settling time, static error, etc.
    - Interactive visualization using Plotly
"""

import math
from typing import Dict

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .function import (
    _falling_step,
    damping_degree,
    find_step_function,
    get_lower_upper_bound,
    integral_absolute_error,
    integral_squared_error,
    integral_time_absolute_error,
    maximum_deviation,
    oscillation_count,
    overshoot,
    peak_time,
    performance_index,
    rise_time,
    settling_time,
    static_error,
    steady_state_value,
)

# Color palette for plots
COLORS = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D", "#6A994E", "#7209B7"]


def _sample_position(seconds: float, dt: float) -> float:
    """Snap roundoff at a sample boundary while keeping off-grid times."""
    position = float(seconds / dt)
    if not math.isfinite(position):
        raise ValueError("Invalid sample position")
    nearest = round(position)
    # For example, 0.3 / 0.1 is just below 3 in binary floating point.
    return (
        float(nearest)
        if abs(position - nearest) <= 4 * math.ulp(position)
        else position
    )


def _tracking_mask(count: int, dt: float, start: float, end: float) -> np.ndarray:
    """Select output timestamps in (start, end] on a uniform sampling grid."""
    if not np.isfinite(start) or not np.isfinite(end) or start < 0 or end <= start:
        raise ValueError("Invalid assessment window")
    first = _sample_position(start, dt)
    last = _sample_position(end, dt)
    if last > count - 1:
        raise ValueError("Invalid assessment window")
    indices = np.arange(count)
    mask = (indices > first) & (indices <= last)
    if not mask.any():
        raise ValueError("Empty assessment window")
    return mask


class ControlBenchmark:
    """Class for control system evaluation and beautiful plot generation.

    Provides tools for analyzing transient process quality
    in automatic control systems with results visualization.
    """

    def benchmarking_one_step(
        self,
        control_signal: np.ndarray,
        system_signal: np.ndarray,
        signal_val: float,
        dt: float,
    ) -> dict:
        """
        Evaluate control system on one step and return extended set of results as dictionary.

        Args:
            control_signal (numpy.ndarray): System control signal.
            system_signal (numpy.ndarray): System signal that is affected by control.
            signal_val (float): Signal value from which the step function begins.
            dt (float): Discretization step.

        Returns:
            dict: Dictionary with control system evaluation results:
                  - "overshoot" (float): overshoot (%),
                  - "settling_time" (float): settling time (s),
                  - "damping_degree" (float): damping degree,
                  - "static_error" (float): static error,
                  - "rise_time" (float): rise time (s),
                  - "peak_time" (float): peak time (s),
                  - "maximum_deviation" (float): maximum deviation,
                  - "iae" (float): integral absolute error,
                  - "ise" (float): integral squared error,
                  - "itae" (float): integral time absolute error,
                  - "oscillation_count" (int): oscillation count,
                  - "steady_state_value" (float): mean of the last 10% of the response,
                  - "performance_index" (float): comprehensive quality index.
        """
        if not np.isfinite(dt) or dt <= 0 or not np.isfinite(signal_val):
            raise ValueError("Expected positive finite dt and finite signal_val")
        step_reference, step_response = find_step_function(
            control_signal, system_signal, signal_val=signal_val
        )
        if (
            step_reference.size == 0
            or not np.isfinite(step_reference).all()
            or not np.isfinite(step_response).all()
        ):
            raise ValueError("Expected nonempty finite step signals")
        falling = _falling_step(control_signal, signal_val)
        control_signal, system_signal = step_reference, step_response

        # Main metrics
        overshooting = overshoot(control_signal, system_signal)
        cnt_time = settling_time(control_signal, system_signal)
        directed_response = -system_signal if falling else system_signal
        damp = damping_degree(directed_response)
        static_err = static_error(control_signal, system_signal)

        # Additional metrics
        rise_t = rise_time(control_signal, system_signal)
        peak_t = peak_time(directed_response)
        max_dev = maximum_deviation(control_signal, system_signal)
        iae = integral_absolute_error(control_signal, system_signal, dt)
        ise = integral_squared_error(control_signal, system_signal, dt)
        itae = integral_time_absolute_error(control_signal, system_signal, dt)
        osc_count = oscillation_count(system_signal)
        steady_val = steady_state_value(system_signal)
        perf_idx = performance_index(control_signal, system_signal, dt)

        return {
            "overshoot": overshooting,
            "settling_time": cnt_time * dt if cnt_time is not None else None,
            "damping_degree": damp,
            "static_error": static_err,
            "rise_time": rise_t * dt if rise_t is not None else None,
            "peak_time": peak_t * dt if peak_t is not None else None,
            "maximum_deviation": max_dev,
            "iae": iae,
            "ise": ise,
            "itae": itae,
            "oscillation_count": osc_count,
            "steady_state_value": steady_val,
            "performance_index": perf_idx,
        }

    def benchmarking_step_response(
        self, control_signal, system_signal, signal_val, dt, *, tolerance=0.05
    ):
        """Step metrics plus settling/overshoot relative to the commanded step.

        Existing metrics retain their final-output conventions. New
        ``command_settling_time`` and ``command_overshoot`` use the requested
        final level and step amplitude, including descending/nonzero-base steps.
        """
        reference = np.asarray(control_signal, dtype=float)
        output = np.asarray(system_signal, dtype=float)
        if (
            reference.ndim != 1
            or output.shape != reference.shape
            or reference.size < 2
            or not np.isfinite(reference).all()
            or not np.isfinite(output).all()
        ):
            raise ValueError("Expected matching finite one-dimensional signals")
        if (
            not np.isfinite(dt)
            or dt <= 0
            or not np.isfinite(tolerance)
            or tolerance <= 0
        ):
            raise ValueError("dt and tolerance must be finite and positive")
        amplitude = float(reference[-1] - signal_val)
        if amplitude == 0:
            raise ValueError("Commanded step amplitude must be nonzero")
        metrics = self.benchmarking_one_step(reference, output, signal_val, dt)
        ref, response = find_step_function(reference, output, signal_val)
        if not np.allclose(ref, reference[-1]):
            raise ValueError("Expected one constant reference after the step")
        band = tolerance * abs(amplitude)
        outside = np.flatnonzero(
            (response < reference[-1] - band) | (response > reference[-1] + band)
        )
        settled = int(outside[-1] + 1) if len(outside) else 0
        metrics["command_settling_time"] = (
            settled * dt if settled < len(response) else None
        )
        metrics["command_overshoot"] = float(
            max(
                0.0,
                np.max(np.sign(amplitude) * (response - signal_val)) / abs(amplitude)
                - 1.0,
            )
            * 100
        )
        return metrics

    def tracking_metrics(
        self,
        reference,
        output,
        dt,
        *,
        start=0.0,
        end=None,
        tolerance=None,
        actions=None,
    ):
        """Assess multichannel tracking over ``(start, end]`` in signal units.

        Output has shape (N, channels), or (N,) for one channel. A reference
        can be scalar, a constant channel vector, or a matching schedule.
        Actions, when supplied, have N-1 rows for the preceding physical
        intervals. Integral errors use a rectangle sum at output timestamps.
        Recovery is relative to start and requires staying within the absolute
        tolerance to the end; None means it was not reached.
        """
        output, reference, times, mask = self._tracking_samples(
            reference, output, dt, start, end
        )
        target = reference[mask]
        measured = output[mask]
        error = target - measured
        result = dict(
            rmse=np.sqrt(np.mean(error**2, axis=0)),
            mae=np.mean(abs(error), axis=0),
            combined_rmse=float(np.sqrt(np.mean(np.sum(error**2, axis=1)))),
            iae=float(np.sum(abs(error)) * dt),
            peak_error=np.max(abs(error), axis=0),
            final_error=error[-1].copy(),
        )
        if tolerance is not None:
            tolerance = np.asarray(tolerance, dtype=float)
            if (
                tolerance.shape not in ((), (output.shape[1],))
                or not np.isfinite(tolerance).all()
                or np.any(tolerance <= 0)
            ):
                raise ValueError(
                    "tolerance must be positive, scalar or one per channel"
                )
            outside = np.flatnonzero(
                np.any(
                    (measured < target - tolerance) | (measured > target + tolerance),
                    axis=1,
                )
            )
            settled = int(outside[-1] + 1) if len(outside) else 0
            result["recovery_time"] = (
                float(times[mask][settled] - start) if settled < len(error) else None
            )
        if actions is not None:
            actions = np.asarray(actions, dtype=float)
            if actions.ndim == 1:
                actions = actions[:, None]
            if (
                actions.ndim != 2
                or actions.shape[0] != len(output) - 1
                or actions.shape[1] == 0
                or not np.isfinite(actions).all()
            ):
                raise ValueError("actions must have N-1 finite rows")
            selected = actions[mask[1:]]
            result.update(
                control_rms=float(np.sqrt(np.mean(selected**2))),
                control_peak=float(np.max(abs(selected))),
                control_variation=float(np.sum(abs(np.diff(selected, axis=0)))),
            )
        return result

    @staticmethod
    def _tracking_samples(reference, output, dt, start, end):
        """Validate tracking signals and select the assessment timestamps."""
        output = np.asarray(output, dtype=float)
        if output.ndim == 1:
            output = output[:, None]
        if (
            output.ndim != 2
            or output.shape[0] < 2
            or output.shape[1] == 0
            or not np.isfinite(output).all()
        ):
            raise ValueError("output must contain at least two finite samples")
        reference = np.asarray(reference, dtype=float)
        if output.shape[1] == 1 and reference.shape == (len(output),):
            reference = reference[:, None]
        try:
            reference = np.broadcast_to(reference, output.shape)
        except ValueError as exc:
            raise ValueError("reference does not match output") from exc
        if not np.isfinite(reference).all() or not np.isfinite(dt) or dt <= 0:
            raise ValueError("reference must be finite and dt positive")
        times = np.arange(len(output)) * dt
        end = times[-1] if end is None else float(end)
        mask = _tracking_mask(len(output), dt, start, end)
        return output, reference, times, mask

    # Backward-compatible alias for the old misspelled method name
    becnchmarking_one_step = benchmarking_one_step

    def plot(
        self,
        control_signal: np.ndarray,
        system_signal: np.ndarray,
        signal_val: float,
        dt: float,
        tps: np.ndarray,
        figsize: tuple = (1600, 1000),
        title: str = "Control System Analysis",
    ):
        """
        Build interactive control system analysis plot using Plotly.

        Args:
            control_signal (numpy.ndarray): System control signal.
            system_signal (numpy.ndarray): System signal that is affected by control.
            signal_val (float): Signal value from which the step function begins.
            dt (float): Discretization step.
            tps (numpy.ndarray): Array of time stamps.
            figsize (tuple): Plot size in pixels, defaults to (1600, 1000).
            title (str): Plot title.
        """
        # Get metrics
        metrics = self.benchmarking_one_step(
            control_signal, system_signal, signal_val, dt
        )
        control_signal_step, system_signal_step = find_step_function(
            control_signal, system_signal, signal_val=signal_val
        )
        lower, upper = get_lower_upper_bound(control_signal_step)
        ntime = tps[: len(control_signal_step)]

        # Создаем подграфики
        fig = make_subplots(
            rows=2,
            cols=2,
            column_widths=[0.7, 0.3],
            row_heights=[0.7, 0.3],
            specs=[
                [{"type": "scatter"}, {"type": "table"}],
                [{"type": "scatter", "colspan": 2}, None],
            ],
            subplot_titles=(
                "Transient Process",
                "Quality Metrics",
                "Control Error",
            ),
            vertical_spacing=0.08,
            horizontal_spacing=0.05,
        )

        # Основной график - переходный процесс
        # Задающий сигнал
        fig.add_trace(
            go.Scatter(
                x=ntime,
                y=control_signal_step,
                mode="lines",
                name="Задающий сигнал",
                line=dict(color=COLORS[0], width=3),
                hovertemplate="Время: %{x:.3f}с<br>Амплитуда: %{y:.3f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

        # Выходной сигнал
        fig.add_trace(
            go.Scatter(
                x=ntime,
                y=system_signal_step,
                mode="lines",
                name="Выходной сигнал",
                line=dict(color=COLORS[1], width=3),
                hovertemplate="Время: %{x:.3f}с<br>Амплитуда: %{y:.3f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

        # Зона установления (±5%)
        fig.add_trace(
            go.Scatter(
                x=ntime,
                y=upper,
                mode="lines",
                name="Верхняя граница (±5%)",
                line=dict(color=COLORS[2], width=1, dash="dash"),
                showlegend=False,
                hovertemplate="Время: %{x:.3f}с<br>Верхняя граница: %{y:.3f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=ntime,
                y=lower,
                mode="lines",
                name="Зона установления (±5%)",
                line=dict(color=COLORS[2], width=1, dash="dash"),
                fill="tonexty",
                fillcolor=f"rgba{tuple(list(px.colors.hex_to_rgb(COLORS[2])) + [0.2])}",
                hovertemplate="Время: %{x:.3f}с<br>Нижняя граница: %{y:.3f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

        # Время установления
        if (
            metrics["settling_time"] is not None
            and metrics["settling_time"] <= ntime[-1]
        ):
            fig.add_shape(
                type="line",
                x0=metrics["settling_time"],
                x1=metrics["settling_time"],
                y0=min(system_signal),
                y1=max(system_signal),
                line=dict(color=COLORS[3], width=2),
                row=1,
                col=1,
            )
            fig.add_annotation(
                x=metrics["settling_time"],
                y=max(system_signal),
                text=f"ts = {metrics['settling_time']:.3f}с",
                showarrow=False,
                yshift=10,
                row=1,
                col=1,
            )

        # Mark the largest excursion in the direction of the step.
        falling = _falling_step(control_signal, signal_val)
        extremum = "Минимум" if falling else "Максимум"
        peak_idx = (
            np.argmin(system_signal_step) if falling else np.argmax(system_signal_step)
        )
        peak_val = system_signal_step[peak_idx]
        peak_at = ntime[peak_idx]

        fig.add_trace(
            go.Scatter(
                x=[peak_at],
                y=[peak_val],
                mode="markers",
                name=f"{extremum}: {peak_val:.3f}",
                marker=dict(color=COLORS[3], size=10, symbol="circle"),
                hovertemplate=(
                    f"{extremum}<br>Время: {peak_at:.3f}с"
                    f"<br>Значение: {peak_val:.3f}"
                    f"<br>Перерегулирование: {metrics['overshoot']:.1f}%"
                    "<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

        # Таблица с метриками
        table_data = [
            ["Перерегулирование", f'{metrics["overshoot"]:.2f}%'],
            [
                "Время установления",
                (
                    f'{metrics["settling_time"]:.3f}с'
                    if metrics["settling_time"] is not None
                    else "N/A"
                ),
            ],
            [
                "Время нарастания",
                (
                    f'{metrics["rise_time"]:.3f}с'
                    if metrics["rise_time"] is not None
                    else "N/A"
                ),
            ],
            [
                "Время пика",
                (
                    f'{metrics["peak_time"]:.3f}с'
                    if metrics["peak_time"] is not None
                    else "N/A"
                ),
            ],
            ["Степень затухания", f'{metrics["damping_degree"]:.3f}'],
            ["Статическая ошибка", f'{metrics["static_error"]:.4f}'],
            ["Макс. отклонение", f'{metrics["maximum_deviation"]:.3f}'],
            ["Количество колебаний", f'{metrics["oscillation_count"]}'],
            ["IAE", f'{metrics["iae"]:.2f}'],
            ["ISE", f'{metrics["ise"]:.2f}'],
            ["ITAE", f'{metrics["itae"]:.2f}'],
            ["Индекс качества", f'{metrics["performance_index"]:.3f}'],
        ]

        # Создаем таблицу
        fig.add_trace(
            go.Table(
                header=dict(
                    values=["<b>Метрика</b>", "<b>Значение</b>"],
                    fill_color=COLORS[0],
                    font=dict(color="white", size=12),
                    align="center",
                ),
                cells=dict(
                    values=[
                        [row[0] for row in table_data],
                        [row[1] for row in table_data],
                    ],
                    fill_color=[["#E8F4FD", "#F8F9FA"] * len(table_data)],
                    font=dict(size=11),
                    align="center",
                    height=25,
                ),
            ),
            row=1,
            col=2,
        )

        # График ошибки во времени
        error_signal = control_signal_step - system_signal_step

        fig.add_trace(
            go.Scatter(
                x=ntime,
                y=error_signal,
                mode="lines",
                name="Ошибка регулирования",
                line=dict(color=COLORS[3], width=2),
                fill="tozeroy",
                fillcolor=f"rgba{tuple(list(px.colors.hex_to_rgb(COLORS[3])) + [0.3])}",
                hovertemplate="Время: %{x:.3f}с<br>Ошибка: %{y:.3f}<extra></extra>",
            ),
            row=2,
            col=1,
        )

        # Нулевая линия для ошибки
        fig.add_shape(
            type="line",
            x0=ntime[0],
            x1=ntime[-1],
            y0=0,
            y1=0,
            line=dict(color="black", width=1, dash="solid"),
            row=2,
            col=1,
        )

        # Настройка макета
        # Преобразуем figsize в пиксели (минимум 10 для каждого измерения)
        width_px = max(figsize[0] * 100, 10) if figsize[0] < 50 else figsize[0]
        height_px = max(figsize[1] * 100, 10) if figsize[1] < 50 else figsize[1]

        fig.update_layout(
            title=dict(text=title, x=0.5, font=dict(size=16, color="black")),
            width=width_px,
            height=height_px,
            showlegend=True,
            legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02),
            template="plotly_white",
        )

        # Настройка осей
        fig.update_xaxes(
            title_text="Время, с",
            row=1,
            col=1,
            showgrid=True,
            gridwidth=1,
            gridcolor="lightgray",
        )
        fig.update_yaxes(
            title_text="Амплитуда",
            row=1,
            col=1,
            showgrid=True,
            gridwidth=1,
            gridcolor="lightgray",
        )
        fig.update_xaxes(
            title_text="Время, с",
            row=2,
            col=1,
            showgrid=True,
            gridwidth=1,
            gridcolor="lightgray",
        )
        fig.update_yaxes(
            title_text="Ошибка",
            row=2,
            col=1,
            showgrid=True,
            gridwidth=1,
            gridcolor="lightgray",
        )

        # Показываем график
        fig.show()

        return metrics

    def compare_systems(
        self,
        systems_data: Dict[str, Dict],
        signal_val: float,
        dt: float,
        figsize: tuple = (1800, 1200),
    ) -> Dict[str, Dict]:
        """Compare multiple control systems on a single interactive plot.

        Args:
            systems_data: Mapping from system name to a dictionary with keys:
                - ``control_signal``: reference/command signal (np.ndarray)
                - ``system_signal``: system response (np.ndarray)
                - ``time``: time stamps for plotting (np.ndarray)
            signal_val: Threshold value used to detect the step start.
            dt: Discretization time step used for metric conversions.
            figsize: Plot size in pixels. Defaults to ``(1800, 1200)``.

        Returns:
            Dict[str, Dict]: Mapping from system name to computed metrics.
        """
        # Создаем подграфики
        fig = make_subplots(
            rows=2,
            cols=2,
            column_widths=[0.7, 0.3],
            row_heights=[0.7, 0.3],
            specs=[
                [{"type": "scatter"}, {"type": "table"}],
                [{"type": "scatter", "colspan": 2}, None],
            ],
            subplot_titles=(
                "Сравнение систем управления",
                "Сравнительная таблица",
                "Сравнение ошибок регулирования",
            ),
            vertical_spacing=0.08,
            horizontal_spacing=0.05,
        )

        all_metrics: Dict[str, Dict] = {}

        if not systems_data:
            return all_metrics

        # Строим задающий сигнал (один для всех)
        first_system = list(systems_data.values())[0]
        control_step, _ = find_step_function(
            first_system["control_signal"],
            first_system["system_signal"],
            signal_val=signal_val,
        )
        ntime_ref = first_system["time"][: len(control_step)]

        fig.add_trace(
            go.Scatter(
                x=ntime_ref,
                y=control_step,
                mode="lines",
                name="Задающий сигнал",
                line=dict(color="black", width=3, dash="solid"),
                hovertemplate="Время: %{x:.3f}с<br>Амплитуда: %{y:.3f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

        for i, (system_name, data) in enumerate(systems_data.items()):
            color = COLORS[i % len(COLORS)]

            # Получаем метрики для каждой системы
            metrics = self.benchmarking_one_step(
                data["control_signal"], data["system_signal"], signal_val, dt
            )
            all_metrics[system_name] = metrics

            # Находим переходную функцию
            control_step, system_step = find_step_function(
                data["control_signal"], data["system_signal"], signal_val=signal_val
            )

            # Обрезаем время под длину сигнала
            ntime = data["time"][: len(system_step)]

            # Строим сигналы систем
            fig.add_trace(
                go.Scatter(
                    x=ntime,
                    y=system_step,
                    mode="lines",
                    name=system_name,
                    line=dict(color=color, width=2.5),
                    hovertemplate=f"{system_name}<br>Время: %{{x:.3f}}с<br>Амплитуда: %{{y:.3f}}<extra></extra>",
                ),
                row=1,
                col=1,
            )

            # Отмечаем время установления
            if (
                metrics["settling_time"] is not None
                and metrics["settling_time"] <= ntime[-1]
            ):
                fig.add_shape(
                    type="line",
                    x0=metrics["settling_time"],
                    x1=metrics["settling_time"],
                    y0=min(system_step),
                    y1=max(system_step),
                    line=dict(color=color, width=1.5, dash="dash"),
                    opacity=0.6,
                    row=1,
                    col=1,
                )

            # Добавляем ошибки на нижний график
            error_signal = control_step[: len(system_step)] - system_step
            fig.add_trace(
                go.Scatter(
                    x=ntime,
                    y=error_signal,
                    mode="lines",
                    name=f"{system_name} (ошибка)",
                    line=dict(color=color, width=2),
                    hovertemplate=f"{system_name}<br>Время: %{{x:.3f}}с<br>Ошибка: %{{y:.3f}}<extra></extra>",
                ),
                row=2,
                col=1,
            )

        # Подготавливаем данные для таблицы сравнения
        table_data = []
        headers = [
            "Система",
            "Перерег.%",
            "Время уст.",
            "Время нар.",
            "Колеб.",
            "IAE",
            "Индекс кач.",
        ]

        for system_name, metrics in all_metrics.items():
            row = [
                system_name[:8] + "..." if len(system_name) > 8 else system_name,
                f'{metrics["overshoot"]:.1f}',
                (
                    f'{metrics["settling_time"]:.2f}'
                    if metrics["settling_time"] is not None
                    else "N/A"
                ),
                (
                    f'{metrics["rise_time"]:.2f}'
                    if metrics["rise_time"] is not None
                    else "N/A"
                ),
                f'{metrics["oscillation_count"]}',
                f'{metrics["iae"]:.1f}',
                f'{metrics["performance_index"]:.2f}',
            ]
            table_data.append(row)

        # Создаем таблицу сравнения
        fig.add_trace(
            go.Table(
                header=dict(
                    values=headers,
                    fill_color="#2E86AB",
                    font=dict(color="white", size=10),
                    align="center",
                    height=30,
                ),
                cells=dict(
                    values=list(zip(*table_data)),
                    fill_color=[["#F8F9FA", "#E8F4FD"] * len(table_data)],
                    align="center",
                    font=dict(size=9),
                    height=25,
                ),
            ),
            row=1,
            col=2,
        )

        # Настройка осей и макета
        fig.update_xaxes(
            title_text="Время, с",
            row=1,
            col=1,
            showgrid=True,
            gridwidth=0.5,
            gridcolor="lightgray",
        )
        fig.update_yaxes(
            title_text="Амплитуда",
            row=1,
            col=1,
            showgrid=True,
            gridwidth=0.5,
            gridcolor="lightgray",
        )

        fig.update_xaxes(
            title_text="Время, с",
            row=2,
            col=1,
            showgrid=True,
            gridwidth=0.5,
            gridcolor="lightgray",
        )
        fig.update_yaxes(
            title_text="Ошибка регулирования",
            row=2,
            col=1,
            showgrid=True,
            gridwidth=0.5,
            gridcolor="lightgray",
        )

        # Добавляем нулевую линию на график ошибок
        fig.add_shape(
            type="line",
            x0=ntime_ref[0],
            x1=ntime_ref[-1],
            y0=0,
            y1=0,
            line=dict(color="black", width=1),
            opacity=0.5,
            row=2,
            col=1,
        )

        # Обновляем общий макет
        # Преобразуем figsize в пиксели (минимум 10 для каждого измерения)
        width_px = max(figsize[0] * 100, 10) if figsize[0] < 50 else figsize[0]
        height_px = max(figsize[1] * 100, 10) if figsize[1] < 50 else figsize[1]

        fig.update_layout(
            height=height_px,
            width=width_px,
            title=dict(
                text="Сравнительный анализ систем управления",
                x=0.5,
                font=dict(size=16, color="black"),
            ),
            showlegend=True,
            legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02),
            template="plotly_white",
        )

        fig.show()

        return all_metrics

    def generate_report(
        self,
        control_signal: np.ndarray,
        system_signal: np.ndarray,
        signal_val: float,
        dt: float,
        system_name: str = "Система управления",
    ) -> str:
        """Generate a formatted text report with control quality metrics.

        Args:
            control_signal: Reference/command signal.
            system_signal: System response signal.
            signal_val: Threshold value used to detect the step start.
            dt: Discretization time step.
            system_name: Label used in the report header.

        Returns:
            str: Formatted report string.
        """
        metrics = self.benchmarking_one_step(
            control_signal, system_signal, signal_val, dt
        )

        # Форматируем значения для отчета
        settling_time_str = (
            f"{metrics['settling_time']:>8.3f} с"
            if metrics["settling_time"] is not None
            else "     N/A"
        )
        rise_time_str = (
            f"{metrics['rise_time']:>8.3f} с"
            if metrics["rise_time"] is not None
            else "     N/A"
        )
        peak_time_str = (
            f"{metrics['peak_time']:>8.3f} с"
            if metrics["peak_time"] is not None
            else "     N/A"
        )

        report = f"""
╔══════════════════════════════════════════════════════════════╗
║                    ОТЧЕТ О КАЧЕСТВЕ УПРАВЛЕНИЯ               ║
╠══════════════════════════════════════════════════════════════╣
║ Система: {system_name:<47} ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║ 📊 ОСНОВНЫЕ ПОКАЗАТЕЛИ КАЧЕСТВА:                            ║
║                                                              ║
║ • Перерегулирование:     {metrics['overshoot']:>8.2f}%                    ║
║ • Время установления:    {settling_time_str}                   ║
║ • Время нарастания:      {rise_time_str}                   ║
║ • Время пика:            {peak_time_str}                   ║
║ • Степень затухания:     {metrics['damping_degree']:>8.3f}                      ║
║ • Статическая ошибка:    {metrics['static_error']:>8.4f}                      ║
║ • Макс. отклонение:      {metrics['maximum_deviation']:>8.3f}                      ║
║ • Количество колебаний:  {metrics['oscillation_count']:>8}                        ║
║                                                              ║
╠══════════════════════════════════════════════════════════════╣
║ 🔢 ИНТЕГРАЛЬНЫЕ КРИТЕРИИ:                                   ║
║                                                              ║
║ • IAE (Интегр. абс. ошибка):  {metrics['iae']:>10.2f}                ║
║ • ISE (Интегр. кв. ошибка):   {metrics['ise']:>10.2f}                ║
║ • ITAE (Взвеш. по времени):   {metrics['itae']:>10.2f}                ║
║ • Индекс качества:            {metrics['performance_index']:>10.3f}                ║
║                                                              ║
╠══════════════════════════════════════════════════════════════╣
║ 🎯 ОЦЕНКА КАЧЕСТВА:                                         ║
║                                                              ║"""

        # Добавляем оценки качества
        overshoot_rating = (
            "Отлично"
            if metrics["overshoot"] < 5
            else (
                "Хорошо"
                if metrics["overshoot"] < 15
                else ("Удовлетворительно" if metrics["overshoot"] < 25 else "Плохо")
            )
        )
        settling_rating = (
            "Быстро"
            if metrics["settling_time"] is not None and metrics["settling_time"] < 2
            else (
                "Средне"
                if metrics["settling_time"] is not None and metrics["settling_time"] < 5
                else "Медленно"
            )
        )
        error_rating = (
            "Минимальная"
            if abs(metrics["static_error"]) < 0.01
            else ("Малая" if abs(metrics["static_error"]) < 0.05 else "Значительная")
        )

        report += f"""
║ • Перерегулирование:     {overshoot_rating:<15}                    ║
║ • Быстродействие:        {settling_rating:<15}                    ║
║ • Точность:              {error_rating:<15}                    ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
        """

        return report
