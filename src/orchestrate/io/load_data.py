from __future__ import annotations
from pathlib import Path
from .load_sqlite import fetch_all
from ..model.schemas import ScopeRow, AdRow, DeliveryRow, OutcomeRow, SecondaryRow, AdLimitRow, ABTestRow, VideoSegmentRow


class DataStore:
    def __init__(self, dataset_dir: Path):
        self.dataset_dir = dataset_dir
        self.scopes = [ScopeRow(**r) for r in fetch_all(dataset_dir / "case_scopes.sqlite", "select * from case_scopes")]
        self.ads = [AdRow(**r) for r in fetch_all(dataset_dir / "ads.sqlite", "select * from ads")]
        self.deliveries = [DeliveryRow(**r) for r in fetch_all(dataset_dir / "delivery_report.sqlite", "select * from delivery_report")]
        self.outcomes = [OutcomeRow(**r) for r in fetch_all(dataset_dir / "outcome_reports.sqlite", "select * from outcome_reports")]
        self.secondary = [SecondaryRow(**r) for r in fetch_all(dataset_dir / "secondary_reports.sqlite", "select * from secondary_reports")]
        self.limits = [AdLimitRow(**r) for r in fetch_all(dataset_dir / "ad_limits.sqlite", "select * from ad_limits")]
        self.ab_tests = [ABTestRow(**r) for r in fetch_all(dataset_dir / "ab_tests.sqlite", "select * from ab_tests")]
        self.segments = [VideoSegmentRow(**r) for r in fetch_all(dataset_dir / "video_segment_metrics.sqlite", "select * from video_segment_metrics")]

        self.ads_by_id = {a.ad_id: a for a in self.ads}
        self.scope_by_id = {s.scope_id: s for s in self.scopes}
        self.deliveries_by_id = {d.delivery_id: d for d in self.deliveries}

        self.deliveries_by_scope: dict[str, list[DeliveryRow]] = {}
        for d in self.deliveries:
            self.deliveries_by_scope.setdefault(d.scope_id, []).append(d)

        self.outcomes_by_delivery: dict[str, list[OutcomeRow]] = {}
        for r in self.outcomes:
            self.outcomes_by_delivery.setdefault(r.delivery_id, []).append(r)

        self.secondary_by_delivery: dict[str, list[SecondaryRow]] = {}
        for r in self.secondary:
            self.secondary_by_delivery.setdefault(r.delivery_id, []).append(r)

        self.limits_by_scope_ad: dict[tuple[str, str], list[AdLimitRow]] = {}
        for r in self.limits:
            self.limits_by_scope_ad.setdefault((r.scope_id, r.ad_id), []).append(r)

        self.ab_by_delivery: dict[str, list[ABTestRow]] = {}
        self.ab_by_comp: dict[str, list[ABTestRow]] = {}
        for r in self.ab_tests:
            self.ab_by_delivery.setdefault(r.delivery_id, []).append(r)
            self.ab_by_comp.setdefault(r.comparison_id, []).append(r)

        self.segments_by_delivery: dict[str, list[VideoSegmentRow]] = {}
        for r in self.segments:
            self.segments_by_delivery.setdefault(r.delivery_id, []).append(r)

        self.scopes_by_case: dict[str, list[ScopeRow]] = {}
        for s in self.scopes:
            if s.case_id:
                self.scopes_by_case.setdefault(s.case_id, []).append(s)
