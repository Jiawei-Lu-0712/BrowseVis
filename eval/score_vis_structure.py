"""L2 VisStructureScore.

Structural comparison of the agent's Altair chart vs the gold Altair chart.
No image is rendered: each chart's code is executed only to build the Altair
chart object, then we compare the structural representation (mark type, data
mapping, encoding, interaction, config, transform).

"""

from __future__ import annotations

import logging
import threading
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Dict, List, Tuple, Union

import altair as alt
import pandas as pd

from eval.bench_loader import wide_snapshot_path
from eval.chart_exec import run_agent_code_for_chart, run_gold_code_for_chart

ROOT = Path(__file__).resolve().parents[1]
STRUCTURE_LOG_PATH = ROOT / "logs" / "eval_structure" / "score_vis_structure.log"
_LOGGER = logging.getLogger("browsevis.eval.score_vis_structure")
_LOGGER.setLevel(logging.DEBUG)
_LOGGER.propagate = False
_LOG_LOCK = threading.Lock()
_LOG_READY = False


def _log(message: str) -> None:
    """Persist scoring diagnostics without making logging failures break scoring."""
    global _LOG_READY
    try:
        if not _LOG_READY:
            with _LOG_LOCK:
                if not _LOG_READY:
                    STRUCTURE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
                    handler = RotatingFileHandler(
                        STRUCTURE_LOG_PATH,
                        maxBytes=2 * 1024 * 1024,
                        backupCount=3,
                        encoding="utf-8",
                    )
                    handler.setLevel(logging.DEBUG)
                    handler.setFormatter(
                        logging.Formatter(
                            "%(asctime)s %(levelname)s %(threadName)s %(message)s"
                        )
                    )
                    _LOGGER.addHandler(handler)
                    _LOG_READY = True

        lowered = message.casefold()
        if any(token in lowered for token in ("error", "failed", "fatal", "traceback")):
            _LOGGER.error(message)
        elif any(token in lowered for token in ("mismatch", "unexpected", "none")):
            _LOGGER.warning(message)
        else:
            _LOGGER.debug(message)
    except Exception:
        # Diagnostics must never turn a scoreable item into a scoring failure.
        return


class LowLevelMetrics:
    """Low-Level Metrics for evaluating visualizations by structural representation."""

    @staticmethod
    def _sanitize_dict(obj):
        if isinstance(obj, dict):
            ignored_keys = ["field", "as", "title", "axis", "scale", "name", "label"]
            return {k: LowLevelMetrics._sanitize_dict(v) for k, v in obj.items() if k not in ignored_keys}
        elif isinstance(obj, list):
            return [LowLevelMetrics._sanitize_dict(item) for item in obj]
        else:
            return obj

    @staticmethod
    def evaluate_chart_type_match(generated_chart: alt.Chart, reference_chart: alt.Chart) -> float:
        try:
            def extract_mark_type(chart: alt.Chart) -> Union[str, List[str]]:
                try:
                    if hasattr(chart, 'mark') and type(chart.mark) is not alt.utils.schemapi.UndefinedType:
                        if hasattr(chart.mark, 'type'):
                            return chart.mark.type
                        elif isinstance(chart.mark, dict) and 'type' in chart.mark:
                            return chart.mark['type']
                        else:
                            return chart.mark
                    elif hasattr(chart, 'layer') and chart.layer:
                        return [extract_mark_type(layer) for layer in chart.layer]
                    return None
                except Exception as e:
                    _log(f"Error extracting mark type: {str(e)}")
                    return None

            gen_mark = extract_mark_type(generated_chart)
            ref_mark = extract_mark_type(reference_chart)

            if gen_mark is None or ref_mark is None:
                return 0.0

            if not isinstance(gen_mark, list) and not isinstance(ref_mark, list):
                return 1.0 if gen_mark == ref_mark else 0.0

            if isinstance(gen_mark, list) and isinstance(ref_mark, list):
                if len(gen_mark) != len(ref_mark):
                    return 0.0

                for gen_mark_single, ref_mark_single in zip(gen_mark, ref_mark):
                    gen_type = gen_mark_single.get('type') if isinstance(gen_mark_single, dict) else gen_mark_single
                    ref_type = ref_mark_single.get('type') if isinstance(ref_mark_single, dict) else ref_mark_single

                    if gen_type != ref_type:
                        return 0.0

                return 1.0

            return 0.0
        except Exception as e:
            _log(f"Error in evaluate_chart_type_match: {str(e)}")
            return 0.0

    @staticmethod
    def _values_to_dataframe(values: list) -> pd.DataFrame | None:
        if isinstance(values, list) and values and isinstance(values[0], dict):
            df = pd.DataFrame(values)
            return df if not df.empty else None
        return None

    @staticmethod
    def _append_chart_frame(frames: list[pd.DataFrame], seen: set[tuple], df: pd.DataFrame | None) -> None:
        if df is None or df.empty:
            return
        key = (df.shape, tuple(df.columns))
        if key in seen:
            return
        seen.add(key)
        frames.append(df.copy())

    @staticmethod
    def _chart_to_dataframes(chart: alt.Chart) -> list[pd.DataFrame]:
        """Extract all inline tabular datasets from an Altair chart (incl. all layers)."""
        frames: list[pd.DataFrame] = []
        seen: set[tuple] = set()

        try:
            data = getattr(chart, "data", None)
            if isinstance(data, pd.DataFrame):
                LowLevelMetrics._append_chart_frame(frames, seen, data)
        except Exception as exc:
            _log(f"Error extracting root chart dataframe: {exc}")

        try:
            if hasattr(chart, "layer") and chart.layer:
                for layer in chart.layer:
                    layer_data = getattr(layer, "data", None)
                    if isinstance(layer_data, pd.DataFrame):
                        LowLevelMetrics._append_chart_frame(frames, seen, layer_data)
        except Exception as exc:
            _log(f"Error extracting layered chart dataframes: {exc}")

        try:
            chart_dict = chart.to_dict()
            root_data = chart_dict.get("data")
            if isinstance(root_data, dict):
                LowLevelMetrics._append_chart_frame(
                    frames,
                    seen,
                    LowLevelMetrics._values_to_dataframe(root_data.get("values") or []),
                )
            datasets = chart_dict.get("datasets") or {}
            if isinstance(datasets, dict):
                for vals in datasets.values():
                    LowLevelMetrics._append_chart_frame(
                        frames,
                        seen,
                        LowLevelMetrics._values_to_dataframe(vals),
                    )
            for layer in chart_dict.get("layer") or []:
                if not isinstance(layer, dict):
                    continue
                layer_data = layer.get("data") or {}
                if isinstance(layer_data, dict):
                    LowLevelMetrics._append_chart_frame(
                        frames,
                        seen,
                        LowLevelMetrics._values_to_dataframe(layer_data.get("values") or []),
                    )
        except Exception as e:
            _log(f"Error extracting chart dataframes: {e}")

        return frames

    @staticmethod
    def evaluate_data_mapping(
        generated_chart: alt.Chart,
        reference_chart: alt.Chart,
        *,
        item: dict | None = None,
    ) -> float:
        """Compare chart-embedded tables; cross layer pairs and keep best alias-aligned score."""
        try:
            from eval.alias_match import align_tables_for_numeric, score_from_alignment

            gen_frames = LowLevelMetrics._chart_to_dataframes(generated_chart)
            ref_frames = LowLevelMetrics._chart_to_dataframes(reference_chart)
            if not gen_frames or not ref_frames:
                return 0.0

            eps = 0.01
            best = 0.0
            for gen_df in gen_frames:
                for ref_df in ref_frames:
                    matches, comparisons, _detail = align_tables_for_numeric(
                        gen_df, ref_df, item=item, eps=eps
                    )
                    score = score_from_alignment(matches, comparisons, scale=1.0)
                    if score > best:
                        best = score
            return best
        except Exception as e:
            _log(f"Error in evaluate_data_mapping: {str(e)}\n{traceback.format_exc()}")
            return 0.0

    @staticmethod
    def evaluate_encoding_consistency(generated_chart: alt.Chart, reference_chart: alt.Chart) -> float:
        try:
            def extract_encoding(chart: alt.Chart) -> Union[dict, List[dict]]:
                try:
                    if hasattr(chart, 'encoding') and type(chart.encoding) is not alt.utils.schemapi.UndefinedType:
                        return chart.encoding
                    elif hasattr(chart, 'layer') and chart.layer:
                        return [extract_encoding(layer) for layer in chart.layer]
                    return None
                except Exception as e:
                    _log(f"Error extracting encoding: {str(e)}")
                    return None

            gen_encoding = extract_encoding(generated_chart)
            ref_encoding = extract_encoding(reference_chart)

            if gen_encoding is None or ref_encoding is None:
                _log("One or both encodings are None")
                return 0.0

            _log(f"Original gen_encoding: {gen_encoding}")
            _log(f"Original ref_encoding: {ref_encoding}")

            def normalize_encoding(encoding):
                if isinstance(encoding, list):
                    return [normalize_encoding(e) for e in encoding]

                try:
                    if hasattr(encoding, 'to_dict'):
                        encoding_dict = encoding.to_dict()
                    else:
                        encoding_dict = dict(encoding)
                except Exception:
                    _log(f"Failed to convert encoding to dict: {encoding}")
                    return {}

                normalized = {}
                for channel, config in encoding_dict.items():
                    if isinstance(config, dict):
                        channel_info = {}

                        if 'type' in config:
                            channel_info['type'] = config['type']
                        elif 'shorthand' in config and ':' in config['shorthand']:
                            channel_info['type'] = config['shorthand'].split(':')[-1]

                        if 'field' in config:
                            channel_info['field'] = config['field']
                        elif 'shorthand' in config and ':' in config['shorthand']:
                            channel_info['field'] = config['shorthand'].split(':')[0]

                        if 'aggregate' in config:
                            channel_info['aggregate'] = config['aggregate']

                        if 'bin' in config:
                            channel_info['bin'] = config['bin']

                        if 'stack' in config:
                            channel_info['stack'] = config['stack']

                        if 'scale' in config:
                            channel_info['scale'] = config['scale']

                        if 'axis' in config:
                            channel_info['axis'] = config['axis']

                        if 'legend' in config:
                            channel_info['legend'] = config['legend']

                        if 'title' in config:
                            channel_info['title'] = config['title']

                        normalized[channel] = channel_info
                    else:
                        normalized[channel] = {"value": config}

                return normalized

            norm_gen = normalize_encoding(gen_encoding)
            norm_ref = normalize_encoding(ref_encoding)

            def is_channel_equal(enc1, enc2):
                return enc1.get('type') == enc2.get('type')

            def compare_encodings(gen_enc, ref_enc):
                if isinstance(gen_enc, list) and isinstance(ref_enc, list):
                    if len(gen_enc) != len(ref_enc):
                        _log(f"Layer count mismatch: {len(gen_enc)} vs {len(ref_enc)}")
                        return 0.0

                    for gen_layer, ref_layer in zip(gen_enc, ref_enc):
                        if compare_encodings(gen_layer, ref_layer) == 0.0:
                            return 0.0

                    return 1.0

                elif isinstance(gen_enc, dict) and isinstance(ref_enc, dict):
                    all_channels = set(gen_enc.keys()).union(set(ref_enc.keys()))
                    if not all_channels:
                        return 1.0

                    for channel in all_channels:
                        if not (channel in gen_enc and channel in ref_enc and is_channel_equal(gen_enc[channel], ref_enc[channel])):
                            return 0.0

                    return 1.0

                elif isinstance(gen_enc, list) and isinstance(ref_enc, dict):
                    return 0.0

                elif isinstance(gen_enc, dict) and isinstance(ref_enc, list):
                    return 0.0

                else:
                    _log(f"Unexpected encoding types: {type(gen_enc)} vs {type(ref_enc)}")
                    return 0.0

            final_score = compare_encodings(norm_gen, norm_ref)
            _log(f"Final encoding score: {final_score}")

            return final_score

        except Exception as e:
            _log(f"Error in evaluate_encoding_consistency: {str(e)}\n{traceback.format_exc()}")
            return 0.0

    @staticmethod
    def evaluate_interaction_implementation(generated_chart: alt.Chart, reference_chart: alt.Chart) -> float:
        try:
            gen_params = getattr(generated_chart, 'params', None)
            ref_params = getattr(reference_chart, 'params', None)

            if gen_params is None and ref_params is None:
                return 1.0
            elif gen_params is None or ref_params is None:
                return 0.0

            return 1.0 if gen_params == ref_params else 0.0
        except Exception as e:
            _log(f"Error in evaluate_interaction_implementation: {str(e)}")
            return 0.0

    @staticmethod
    def evaluate_chart_config(generated_chart: alt.Chart, reference_chart: alt.Chart) -> float:
        try:
            gen_config = getattr(generated_chart, 'config', None)
            ref_config = getattr(reference_chart, 'config', None)

            if gen_config is None and ref_config is None:
                return 1.0
            elif gen_config is None or ref_config is None:
                return 0.0

            return 1.0 if gen_config == ref_config else 0.0
        except Exception as e:
            _log(f"Error in evaluate_chart_config: {str(e)}")
            return 0.0

    @staticmethod
    def evaluate_transform(generated_chart: alt.Chart, reference_chart: alt.Chart) -> float:
        try:
            def extract_transform(chart: alt.Chart) -> Union[str, List[str]]:
                try:
                    if hasattr(chart, 'transform') and type(chart.transform) is not alt.utils.schemapi.UndefinedType:
                        return chart.transform
                    elif hasattr(chart, 'layer') and chart.layer:
                        transforms = []
                        for layer in chart.layer:
                            layer_transform = extract_transform(layer)
                            if layer_transform is not None:
                                transforms.append(layer_transform)
                        return transforms if transforms else None
                    return None
                except Exception as e:
                    _log(f"Error extracting transform: {str(e)}")
                    return None

            gen_transform = extract_transform(generated_chart)
            ref_transform = extract_transform(reference_chart)

            _log(f"Generated transform: {gen_transform}")
            _log(f"Reference transform: {ref_transform}")

            if gen_transform is None or ref_transform is None:
                if gen_transform is None and ref_transform is None:
                    return 1.0
                return 0.0

            if isinstance(gen_transform, list) and not gen_transform and isinstance(ref_transform, list) and not ref_transform:
                return 1.0

            if not isinstance(gen_transform, list) and not isinstance(ref_transform, list):
                sanitized_gen = LowLevelMetrics._sanitize_dict(gen_transform)
                sanitized_ref = LowLevelMetrics._sanitize_dict(ref_transform)
                return 1.0 if sanitized_gen == sanitized_ref else 0.0

            if isinstance(gen_transform, list) and isinstance(ref_transform, list):
                if len(gen_transform) != len(ref_transform):
                    return 0.0

                for gen_item, ref_item in zip(gen_transform, ref_transform):
                    sanitized_gen_item = LowLevelMetrics._sanitize_dict(gen_item)
                    sanitized_ref_item = LowLevelMetrics._sanitize_dict(ref_item)
                    if sanitized_gen_item != sanitized_ref_item:
                        return 0.0

                return 1.0

            return 0.0
        except Exception as e:
            _log(f"Error in evaluate_transform: {str(e)}\n{traceback.format_exc()}")
            return 0.0

    @staticmethod
    def evaluate_all_metrics(
        generated_chart: alt.Chart,
        reference_chart: alt.Chart,
        *,
        item: dict | None = None,
    ) -> Tuple[Dict[str, float], float]:
        try:
            try:
                chart_type_score = LowLevelMetrics.evaluate_chart_type_match(generated_chart, reference_chart)
            except Exception as e:
                _log(f"Error evaluating chart type: {str(e)}")
                chart_type_score = 0.0

            try:
                data_mapping_score = LowLevelMetrics.evaluate_data_mapping(
                    generated_chart,
                    reference_chart,
                    item=item,
                )
            except Exception as e:
                _log(f"Error evaluating data mapping: {str(e)}")
                data_mapping_score = 0.0

            try:
                encoding_score = LowLevelMetrics.evaluate_encoding_consistency(generated_chart, reference_chart)
            except Exception as e:
                _log(f"Error evaluating encoding: {str(e)}")
                encoding_score = 0.0

            try:
                interaction_score = LowLevelMetrics.evaluate_interaction_implementation(generated_chart, reference_chart)
            except Exception as e:
                _log(f"Error evaluating interaction: {str(e)}")
                interaction_score = 0.0

            try:
                config_score = LowLevelMetrics.evaluate_chart_config(generated_chart, reference_chart)
            except Exception as e:
                _log(f"Error evaluating config: {str(e)}")
                config_score = 0.0

            try:
                transform_score = LowLevelMetrics.evaluate_transform(generated_chart, reference_chart)
            except Exception as e:
                _log(f"Error evaluating transform: {str(e)}")
                transform_score = 0.0

            valid_metrics = 0
            total_score = 0.0

            metrics = {
                'chart_type': chart_type_score,
                'data_mapping': data_mapping_score,
                'encoding': encoding_score,
                'interaction': interaction_score,
                'config': config_score,
                'transform': transform_score
            }

            for score in metrics.values():
                if score is not None:
                    valid_metrics += 1
                    total_score += score

            if valid_metrics == 0:
                overall_score = 0.0
            else:
                overall_score = total_score / valid_metrics

            metrics['overall'] = overall_score

            return metrics, overall_score
        except Exception as e:
            _log(f"Fatal error in evaluate_all_metrics: {str(e)}")
            return {
                'chart_type': 0.0,
                'data_mapping': 0.0,
                'encoding': 0.0,
                'interaction': 0.0,
                'config': 0.0,
                'transform': 0.0,
                'overall': 0.0
            }, 0.0


# ======================================== L2 wrapper ========================================

SUBDIM_KEYS = (
    "chart_type",
    "data_mapping",
    "encoding",
    "interaction",
    "config",
    "transform",
)


def score_vis_structure(viz_code: str, data_table: list[dict], item: dict) -> dict:
    wide_path = wide_snapshot_path(item)
    ref_result = run_gold_code_for_chart(item["gold_code"], wide_path)
    if not ref_result.ok or ref_result.chart is None:
        return {
            "score": 0.0,
            "subscores": {k: 0.0 for k in SUBDIM_KEYS},
            "error": ref_result.stderr,
            "reject_code": ref_result.reject_code,
        }

    agent_result = run_agent_code_for_chart(viz_code, data_table)
    if not agent_result.ok or agent_result.chart is None:
        return {
            "score": 0.0,
            "subscores": {k: 0.0 for k in SUBDIM_KEYS},
            "error": agent_result.stderr,
            "reject_code": agent_result.reject_code,
        }

    metrics, overall = LowLevelMetrics.evaluate_all_metrics(
        agent_result.chart,
        ref_result.chart,
        item=item,
    )

    subscores = {k: round(float(metrics.get(k, 0.0)) * 100.0, 4) for k in SUBDIM_KEYS}
    score = round(float(overall) * 100.0, 4)

    return {
        "score": score,
        "subscores": subscores,
        "raw_metrics": {k: float(metrics.get(k, 0.0)) for k in SUBDIM_KEYS},
    }
