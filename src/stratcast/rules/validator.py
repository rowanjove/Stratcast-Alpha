"""Comprehensive pre-simulation validator for custom multi-stage tournaments."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

from stratcast.rules.custom_schema import CustomStageSpec, CustomTournamentSpec


@dataclass(slots=True)
class ValidationIssue:
    level: Literal_or_str = "error"  # "error" | "warning"
    code: str = ""
    stage_id: str | None = None
    message: str = ""


Literal_or_str = str


@dataclass(slots=True)
class TournamentValidationReport:
    valid: bool
    errors: list[dict[str, str | None]] = field(default_factory=list)
    warnings: list[dict[str, str | None]] = field(default_factory=list)
    stage_order: list[str] = field(default_factory=list)
    total_direct_invites_required: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "valid": self.valid,
            "errors": self.errors,
            "warnings": self.warnings,
            "stage_order": self.stage_order,
            "total_direct_invites_required": self.total_direct_invites_required,
        }


def _expected_advance_capacity(st: CustomStageSpec) -> int:
    if st.advance_count > 0:
        return st.advance_count
    if st.stage_type == "gsl":
        per_group = 3 if st.gsl_mode == "top_3" else 2
        return per_group * st.group_count
    if st.stage_type == "double_elim" and st.is_eight_team_de_group:
        return 3 * st.group_count
    return st.team_count


def validate_custom_tournament(spec: CustomTournamentSpec) -> TournamentValidationReport:
    """
    Validate a CustomTournamentSpec before any simulation runs:
    - Unique stage IDs & acyclic stage dependency graph (topological sort)
    - Reachability from entry stages (no disconnected / dead stages)
    - Participant count vs required direct invites, duplicate teams, seed range
    - Stage transition slot coverage, rank bounds, and termination guarantees
    - Map pool size vs max Best-of compatibility
    - Multi-group divisibility and bracket power-of-two / bye consistency
    """
    errors: list[dict[str, str | None]] = []
    warnings: list[dict[str, str | None]] = []

    def add_err(code: str, msg: str, stage_id: str | None = None) -> None:
        errors.append({"level": "error", "code": code, "stage_id": stage_id, "message": msg})

    def add_warn(code: str, msg: str, stage_id: str | None = None) -> None:
        warnings.append({"level": "warning", "code": code, "stage_id": stage_id, "message": msg})

    # 1. Stage ID uniqueness & DAG cycle check
    stage_map: dict[str, CustomStageSpec] = {}
    for st in spec.stages:
        if st.stage_id in stage_map:
            add_err("DUP_STAGE_ID", f"存在重复阶段 ID: '{st.stage_id}'", st.stage_id)
        stage_map[st.stage_id] = st

    adj: dict[str, list[str]] = defaultdict(list)
    indeg: dict[str, int] = {st.stage_id: 0 for st in spec.stages}
    for st in spec.stages:
        seen_up: set[str] = set()
        for tr in st.transitions:
            src = tr.source_stage_id
            if src == "direct_invite":
                continue
            if src == st.stage_id:
                add_err("SELF_CYCLE", f"阶段 '{st.stage_name}' 不能依赖自身作为输入来源。", st.stage_id)
                continue
            if src not in stage_map:
                add_err(
                    "UNKNOWN_UPSTREAM_STAGE",
                    f"阶段 '{st.stage_name}' 引用了不存在的上游阶段 '{src}'。",
                    st.stage_id,
                )
                continue
            if src not in seen_up:
                adj[src].append(st.stage_id)
                indeg[st.stage_id] = indeg.get(st.stage_id, 0) + 1
                seen_up.add(src)

    q: deque[str] = deque([sid for sid, d in indeg.items() if d == 0])
    topo_order: list[str] = []
    while q:
        cur = q.popleft()
        topo_order.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.push_back(nxt) if hasattr(q, "push_back") else q.append(nxt)

    if len(topo_order) != len(stage_map):
        add_err("CYCLE_DETECTED", "赛事阶段流转存在循环依赖，无法构成合法有向无环图 (DAG)。")

    # 2. Reachability check: multiple disconnected roots without transitions
    if len(spec.stages) > 1:
        roots = [st.stage_id for st in spec.stages if not any(tr.source_stage_id != "direct_invite" for tr in st.transitions)]
        # Verify every root either feeds downstream or warns if orphan stage exists
        for rid in roots:
            if not adj[rid]:
                add_warn(
                    "ISOLATED_STAGE",
                    f"阶段 '{stage_map[rid].stage_name}' 未连接至任何后续阶段，将作为独立并列阶段执行。",
                    rid,
                )

    # 3. Participant list checks (duplicate teams, seed continuity, count)
    if spec.participants:
        seen_teams: set[str] = set()
        seen_seeds: set[int] = set()
        for p in spec.participants:
            if p.team_id in seen_teams:
                add_err("DUP_PARTICIPANT", f"参赛名单中存在重复战队 '{p.team_name or p.team_id}'。")
            seen_teams.add(p.team_id)
            if p.slot_seed in seen_seeds:
                add_err("DUP_SEED", f"初始种子位 #{p.slot_seed} 存在冲突重复。")
            seen_seeds.add(p.slot_seed)
            if p.slot_seed > spec.team_count:
                add_err("SEED_OOB", f"种子位 #{p.slot_seed} 超出赛事总规模 {spec.team_count}。")
        if len(spec.participants) != spec.team_count:
            add_err(
                "PARTICIPANT_COUNT_MISMATCH",
                f"赛事配置规模为 {spec.team_count} 支队伍，但当前已选参赛名单共 {len(spec.participants)} 支。",
            )

    # 4. Direct invite total & per-stage checks
    total_direct_invites = 0
    for st in spec.stages:
        # Map pool vs Best-of check
        pool = st.map_pool if st.map_pool else spec.default_map_pool
        max_bo = st.max_best_of()
        min_maps_needed = max_bo - (1 if st.stage_type == "double_elim" and st.wb_winner_map_advantage == 1 else 0)
        if not spec.map_reuse_allowed and len(pool) < min_maps_needed:
            add_err(
                "MAP_POOL_TOO_SMALL",
                f"阶段 '{st.stage_name}' 最高局制为 BO{max_bo}，在不允许重复用图时需要至少 {min_maps_needed} 张地图，当前图池仅 {len(pool)} 张。",
                st.stage_id,
            )

        # Group count & team count compatibility
        if st.group_count > 1 and st.team_count % st.group_count != 0:
            add_err(
                "GROUP_DIVISIBILITY",
                f"阶段 '{st.stage_name}' 设有 {st.group_count} 个并行小组，但总队伍数 {st.team_count} 不能被 {st.group_count} 整除。",
                st.stage_id,
            )
        per_group = st.team_count // st.group_count

        if st.stage_type == "gsl" and per_group != 4:
            add_err(
                "GSL_TEAM_COUNT",
                f"阶段 '{st.stage_name}' 为 GSL 分组赛，每组必须恰好为 4 支战队（当前每组 {per_group} 支）。",
                st.stage_id,
            )
        if st.stage_type == "double_elim" and st.is_eight_team_de_group and per_group != 8:
            add_err(
                "DE_GROUP_8_COUNT",
                f"阶段 '{st.stage_name}' 启用了 8 队双败小组晋级模式，每组必须为 8 支战队（当前每组 {per_group} 支）。",
                st.stage_id,
            )
        if st.stage_type == "swiss":
            if per_group < 4:
                add_err(
                    "SWISS_TOO_FEW_TEAMS",
                    f"阶段 '{st.stage_name}' 为瑞士轮，至少需要 4 支战队（当前 {per_group} 支）。",
                    st.stage_id,
                )
            if per_group % 2 == 1:
                add_warn(
                    "SWISS_ODD_BYE",
                    f"阶段 '{st.stage_name}' 参赛队伍数为奇数 ({per_group} 支)，将自动应用轮空规则（每轮最低排名未轮空活跃队伍轮空并计 1 胜）。",
                    st.stage_id,
                )
            # Termination guarantee check
            eff_max_r = st.max_rounds or (st.wins_to_advance + st.losses_to_eliminate - 1)
            if eff_max_r < 1:
                add_err("SWISS_NON_TERMINATING", f"阶段 '{st.stage_name}' 轮次上限非法。", st.stage_id)
            if st.max_rounds is not None and st.max_rounds < st.wins_to_advance:
                add_warn(
                    "SWISS_TRUNCATED_ROUNDS",
                    f"阶段 '{st.stage_name}' 最大轮次 ({st.max_rounds}) 小于晋级胜场门槛 ({st.wins_to_advance})，结束时将按当前积分+Buchholz 强制截断排位。",
                    st.stage_id,
                )

        if st.stage_type in ("single_elim", "double_elim") and (per_group & (per_group - 1)) != 0:
            add_warn(
                "ELIM_BYE_AUTO",
                f"阶段 '{st.stage_name}' 参赛数 ({per_group}) 非 2 的幂次，高顺位种子将自动在首轮轮空晋级。",
                st.stage_id,
            )

        if st.advance_count > st.team_count:
            add_err(
                "ADVANCE_GT_TEAMS",
                f"阶段 '{st.stage_name}' 晋级名额 ({st.advance_count}) 大于参赛队伍数 ({st.team_count})。",
                st.stage_id,
            )
        if st.advance_count > 0 and st.eliminate_count > 0 and st.advance_count + st.eliminate_count != st.team_count:
            add_err(
                "ADV_ELIM_SUM_MISMATCH",
                f"阶段 '{st.stage_name}' 晋级人数 ({st.advance_count}) + 淘汰人数 ({st.eliminate_count}) != 阶段队伍数 ({st.team_count})。",
                st.stage_id,
            )

        # Transitions slot coverage
        if st.transitions:
            covered = [False] * st.team_count
            for tr in st.transitions:
                s_lo, s_hi = tr.slot_range
                if s_lo < 1 or s_hi > st.team_count or s_lo > s_hi:
                    add_err(
                        "SLOT_RANGE_OOB",
                        f"阶段 '{st.stage_name}' 槽位区间 [{s_lo}, {s_hi}] 越界（阶段共 {st.team_count} 席）。",
                        st.stage_id,
                    )
                    continue
                cnt = s_hi - s_lo + 1
                for pos in range(s_lo - 1, s_hi):
                    if covered[pos]:
                        add_err(
                            "SLOT_OVERLAP",
                            f"阶段 '{st.stage_name}' 种子槽位 #{pos + 1} 被多个流转规则重复覆盖。",
                            st.stage_id,
                        )
                    covered[pos] = True
                if tr.source_stage_id == "direct_invite":
                    total_direct_invites += cnt
                elif tr.source_stage_id in stage_map:
                    up_st = stage_map[tr.source_stage_id]
                    if tr.rank_range is not None:
                        r_lo, r_hi = tr.rank_range
                        if r_lo < 1 or r_hi > up_st.team_count or (r_hi - r_lo + 1) != cnt:
                            add_err(
                                "RANK_RANGE_MISMATCH",
                                f"阶段 '{st.stage_name}' 从 '{up_st.stage_name}' 截取名次 [{r_lo}, {r_hi}] 与目标槽位数 {cnt} 不匹配。",
                                st.stage_id,
                            )
                    elif tr.selection_mode == "all_advanced":
                        cap = _expected_advance_capacity(up_st)
                        if cap != cnt:
                            add_err(
                                "ADV_COUNT_MISMATCH",
                                f"阶段 '{st.stage_name}' 接收 '{up_st.stage_name}' 全部晋级队伍 ({cap} 支)，但目标槽位长度为 {cnt}。",
                                st.stage_id,
                            )
            if not all(covered):
                missing_slots = [idx + 1 for idx, ok in enumerate(covered) if not ok]
                add_err(
                    "INCOMPLETE_STAGE_SLOTS",
                    f"阶段 '{st.stage_name}' 仍有种子位未分配来源：{missing_slots[:8]}。",
                    st.stage_id,
                )
        else:
            # First/entry stage defaults to direct invite of all team_count
            if spec.stages.index(st) == 0:
                total_direct_invites += st.team_count
            else:
                add_err(
                    "MISSING_STAGE_TRANSITION",
                    f"后续阶段 '{st.stage_name}' 未设置来自上游阶段或直邀的队伍来源规则。",
                    st.stage_id,
                )

    if total_direct_invites != spec.team_count and spec.stages:
        add_err(
            "TOTAL_DIRECT_INVITES_MISMATCH",
            f"各阶段所需直邀队伍总数 ({total_direct_invites}) 与赛事总参赛规模 ({spec.team_count}) 不一致。",
        )

    return TournamentValidationReport(
        valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        stage_order=topo_order,
        total_direct_invites_required=total_direct_invites,
    )
