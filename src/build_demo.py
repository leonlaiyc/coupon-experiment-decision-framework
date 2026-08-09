"""Build the stakeholder JSON, responsive Demo, and generated README."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .build_visuals import chart_titles


EARLY_DISCLAIMER = "Available from Day 14 - a confidence modifier, not a long-term prediction"


def _bi(en: str, zh: str, *, tag: str = "span", css_class: str | None = None) -> str:
    """Render one bilingual text node with Traditional Chinese as the initial copy."""
    class_attribute = f' class="{html.escape(css_class, quote=True)}"' if css_class else ""
    return (
        f'<{tag}{class_attribute} data-i18n-en="{html.escape(en, quote=True)}" '
        f'data-i18n-zh="{html.escape(zh, quote=True)}">{html.escape(zh)}</{tag}>'
    )


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(frame.to_json(orient="records"))


def build_metrics(
    *,
    assigned_users: int,
    policy: dict[str, Any],
    registry: pd.DataFrame,
    snapshots: pd.DataFrame,
    early_diagnostics: pd.DataFrame,
    rolling_economics: pd.DataFrame,
    categories: pd.DataFrame,
    ledger: pd.DataFrame,
    observed_conversion: pd.DataFrame,
    reconciliation: pd.DataFrame,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "build": {
            "artifact_version": 2,
            "simulation_seed": 42,
            "assigned_users": assigned_users,
            "experiments": len(registry),
            "data_classification": "Seeded, deterministic simulated data",
            "source_of_truth": "Experiment-aware SQL output reconciled to normalized raw tables",
        },
        "policy": policy,
        "selected_experiment_id": str(registry.sort_values("iteration").iloc[-1]["experiment_id"]),
        "selected_category_experiment_id": "EXP-002",
        "registry": _records(registry),
        "snapshots": _records(snapshots),
        "early_diagnostics": _records(early_diagnostics),
        "rolling_economics": _records(rolling_economics),
        "categories": _records(categories),
        "learning_ledger": _records(ledger),
        "observed_cumulative_conversion": _records(observed_conversion),
        "reconciliation": _records(reconciliation),
        "limitations": [
            "All cohorts and results are seeded, deterministic simulated data; no company or proprietary data is used.",
            "Beta(1,1) priors and decision thresholds are illustrative configuration, not universal statistical standards.",
            "Posterior probabilities depend on the model, prior, decision policy, and simulated batch-cohort design.",
            "Early behavioral reads are provisional risk screens, not individual predictions or causal classifications.",
            "The timing-pattern comparison among purchasers is descriptive, not a causal treatment effect.",
            "Category evidence is exploratory and is not protected from multiplicity merely because inference is Bayesian.",
            "Net revenue is gross revenue minus modeled discount cost; it is not profit, ROI, or contribution margin.",
            "The multi-experiment sequence is a simulated operating scenario, not a production deployment claim.",
            "Each materially different experiment starts from the same documented weak prior; posteriors are not silently carried forward.",
        ],
    }
    payload["chart_titles"] = chart_titles(payload)
    return payload


def write_metrics(metrics: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _pct(value: float) -> str:
    return f"{value:.1%}"


def _pp(value: float) -> str:
    return f"{value:+.2f}pp"


def _money(value: float) -> str:
    return f"${value:+,.2f}"


def _plain_decision_state(state: str) -> str:
    return {
        "PROCEED CANDIDATE": "Proceed candidate",
        "RISK-CONSTRAINED PROCEED": "Proceed with limited scope",
        "CONTINUE COLLECTING": "Keep collecting",
        "FUTILITY / STOP CANDIDATE": "Futile / stop candidate",
    }.get(state, state.title())


def render_html(metrics: dict[str, Any]) -> str:
    selected = metrics["selected_experiment_id"]
    category_source = metrics["selected_category_experiment_id"]
    registry = sorted(metrics["registry"], key=lambda row: row["iteration"])
    snapshots = metrics["snapshots"]
    early_by_id = {row["experiment_id"]: row for row in metrics["early_diagnostics"]}

    snapshots_by_key = {
        (row["experiment_id"], row["snapshot_day"]): row for row in snapshots
    }
    d7_proceed_count = sum(
        snapshots_by_key[(row["experiment_id"], 7)]["decision_state"]
        == "PROCEED CANDIDATE"
        for row in registry
    )
    d14_limited_count = sum(
        snapshots_by_key[(row["experiment_id"], 14)]["decision_state"]
        == "RISK-CONSTRAINED PROCEED"
        for row in registry
    )

    fast_decision_cards = []
    durability_cards = []
    experiment_names_zh = {
        "EXP-001": "廣泛型優惠券",
        "EXP-002": "優惠方案優化",
        "EXP-003": "定向策略優化",
    }
    treatment_zh = {
        "EXP-001": "所有符合資格品類皆提供 10 美元首次購買優惠券",
        "EXP-002": "所有符合資格品類皆提供 7 美元首次購買優惠券",
        "EXP-003": "針對服飾與生鮮雜貨提供 7 美元首次購買優惠券",
    }
    human_decision_zh = {
        "EXP-001": "第一批使用者持續成熟觀察，同時測試成本較低的優惠。",
        "EXP-002": "依當時最強的早期證據，挑選品類進行定向後續測試。",
        "EXP-003": "僅在轉換與滾動經濟效益同時支持時，審視選擇性推廣。",
    }
    decision_zh = {
        "PROCEED CANDIDATE": "可繼續推進",
        "RISK-CONSTRAINED PROCEED": "限定範圍推進",
        "CONTINUE COLLECTING": "繼續收集資料",
        "FUTILITY / STOP CANDIDATE": "無效／考慮停止",
    }
    flag_zh = {"weak": "偏弱", "mixed": "混合", "elevated": "偏高", "acceptable": "可接受"}
    for row in registry:
        experiment_id = row["experiment_id"]
        d7 = snapshots_by_key[(experiment_id, 7)]
        d14 = snapshots_by_key[(experiment_id, 14)]
        early = early_by_id[experiment_id]
        d180 = next(
            item
            for item in metrics["rolling_economics"]
            if item["experiment_id"] == experiment_id and item["horizon_day"] == 180
        )
        decision_en = _plain_decision_state(d14["decision_state"])
        scope_en = (
            "Keep the next move narrow while the broad offer matures."
            if d14["decision_state"] == "RISK-CONSTRAINED PROCEED"
            else "The early read does not require an added scope restriction."
        )
        scope_zh = (
            "廣泛型優惠仍在成熟觀察時，下一步維持小範圍。"
            if d14["decision_state"] == "RISK-CONSTRAINED PROCEED"
            else "早期讀數目前不需要額外限制推廣範圍。"
        )
        fast_decision_cards.append(
            f"""<article class="fast-card"><div class="meta">{experiment_id} · {_bi(row['experiment_name'], experiment_names_zh[experiment_id])}</div>
            <h3>{_bi(decision_en, decision_zh[d14['decision_state']])}</h3>
            <div class="fast-read"><span>D7</span><strong>{_pp(d7['posterior_mean_lift_pp'])}</strong><small>{_bi('P(meaningful lift)', 'P（達到實務顯著提升）')} {_pct(d7['prob_lift_gt_practical'])}</small></div>
            <div class="fast-read"><span>D14</span><strong>{_pp(d14['posterior_mean_lift_pp'])}</strong><small>{_bi('P(meaningful lift)', 'P（達到實務顯著提升）')} {_pct(d14['prob_lift_gt_practical'])}</small></div>
            <div class="modifier"><strong>{_bi('D14 confidence modifier', 'D14 信心修正')}</strong>
            <span>{_bi('Quality', '品質')}：{_bi(early['quality_flag'], flag_zh[early['quality_flag']])}</span>
            <span>{_bi('Discount dependence', '折扣依賴')}：{_bi(early['discount_dependency_flag'], flag_zh[early['discount_dependency_flag']])}</span>
            <span>{_bi('Purchase timing', '購買時點')}：{_bi(early['borrowed_risk_flag'], flag_zh[early['borrowed_risk_flag']])}</span></div>
            <p class="scope"><strong>{_bi('Scope implication:', '範圍建議：')}</strong> {_bi(scope_en, scope_zh)}</p></article>"""
        )
        durable = d180["net_credible_interval_low"] > 0
        result_en = "Held up" if durable else "Durable economics not established"
        result_zh = "成熟結果支持" if durable else "長期經濟效益尚未建立"
        action_en = "Scale the targeted design narrowly." if durable else "Do not broadly scale this design."
        action_zh = "小範圍推廣此定向方案。" if durable else "不要廣泛推廣此方案。"
        durability_cards.append(
            f"""<article class="durability-card {'held' if durable else 'uncertain'}"><div class="meta">{experiment_id} · {_bi('background result', '背景成熟結果')}</div>
            <h3>{_bi(result_en, result_zh)}</h3>
            <p><strong>{_money(d180['delta_net_revenue_per_user'])}</strong> {_bi('net revenue / assigned user', '每位分派使用者淨收入')}</p>
            <p>{_bi('95% credible interval', '95% 可信區間')} {_money(d180['net_credible_interval_low'])} {_bi('to', '至')} {_money(d180['net_credible_interval_high'])}</p>
            <p class="action"><strong>{_bi('Human action:', '人工決策：')}</strong> {_bi(action_en, action_zh)}</p></article>"""
        )

    experiment_cards = []
    for row in registry:
        experiment_id = row["experiment_id"]
        known_en = (
            "No prior experiment evidence"
            if not row["source_experiment_id"]
            else f"{row['source_experiment_id']} evidence through D{int(row['source_snapshot_day'])} only"
        )
        known_zh = (
            "尚無前序實驗證據"
            if not row["source_experiment_id"]
            else f"僅使用 {row['source_experiment_id']} 截至 D{int(row['source_snapshot_day'])} 的證據"
        )
        experiment_cards.append(
            f"""<article class="experiment-card">
            <div class="meta">{_bi('Iteration', '迭代')} {row['iteration']} · {_bi('Launch calendar', '啟動日')} D{row['start_day']}</div>
            <h3>{_bi(row['experiment_name'], experiment_names_zh[experiment_id])}</h3>
            <dl><div><dt>{_bi('Strategy', '策略')}</dt><dd>{_bi(row['treatment_description'], treatment_zh[experiment_id])}</dd></div>
            <div><dt>{_bi('Known at launch', '啟動時已知')}</dt><dd>{_bi(known_en, known_zh)}</dd></div></dl>
            <p class="human"><strong>{_bi('Human change:', '人工調整：')}</strong> {_bi(row['human_decision'], human_decision_zh[experiment_id])}</p>
            </article>"""
        )

    category_rows = [row for row in metrics["categories"] if row["experiment_id"] == category_source]
    category_names_zh = {
        "apparel": "服飾",
        "beauty": "美妝",
        "electronics": "電子產品",
        "grocery": "生鮮雜貨",
        "home": "居家",
    }
    rollout = [row for row in category_rows if row["stakeholder_action"] == "Selective rollout candidate"]
    non_positive = [row for row in category_rows if "economics non-positive" in row["evidence_status"]]
    uncertain = [row for row in category_rows if "economics uncertain" in row["evidence_status"]]

    def category_names(rows: list[dict[str, Any]], *, language: str) -> str:
        if language == "zh":
            return "、".join(category_names_zh[row["primary_category"]] for row in rows)
        return " + ".join(str(row["primary_category"]).title() for row in rows)

    category_summary = f"""
    <div class="category-row"><strong>{_bi('Evidence', '證據')}</strong><span>{_bi(f'{category_names(rollout, language="en")}: conversion-positive; economics promising.', f'{category_names(rollout, language="zh")}：轉換為正，經濟效益具潛力。')}</span><strong>{_bi('Suggested action', '建議行動')}</strong><span>{_bi('Selective rollout candidates.', '可考慮選擇性推廣。')}</span></div>
    <div class="category-row"><strong>{_bi('Evidence', '證據')}</strong><span>{_bi(f'{category_names(non_positive, language="en")}: conversion-positive; economics non-positive.', f'{category_names(non_positive, language="zh")}：轉換為正，但經濟效益為負。')}</span><strong>{_bi('Suggested action', '建議行動')}</strong><span>{_bi('Investigate offer economics before expanding.', '擴大前先釐清優惠方案的經濟性。')}</span></div>
    <div class="category-row"><strong>{_bi('Evidence', '證據')}</strong><span>{_bi(f'{category_names(uncertain, language="en")}: conversion-positive; economics uncertain.', f'{category_names(uncertain, language="zh")}：轉換為正，但經濟效益仍不確定。')}</span><strong>{_bi('Suggested action', '建議行動')}</strong><span>{_bi('Continue measurement; do not auto-scale.', '持續量測，不自動擴大。')}</span></div>"""

    limitations_zh = [
        "所有群組與結果皆為固定種子、可重現的模擬資料；未使用任何公司或專有資料。",
        "Beta(1,1) 先驗與決策門檻僅為示範設定，並非通用統計標準。",
        "後驗機率取決於模型、先驗、決策政策與模擬批次群組設計。",
        "早期行為讀數是暫時性的風險篩檢，不是個人預測或因果分類。",
        "購買者之間的購買時點比較屬描述性診斷，不是因果處置效果。",
        "品類證據屬探索性分析；採用貝葉斯推論不代表已處理多重比較問題。",
        "淨收入為總收入減去模型化折扣成本；不等同利潤、投資報酬率或貢獻毛利。",
        "多實驗序列是模擬營運情境，不代表已在正式環境部署。",
        "每個實質不同的實驗都從相同且有文件記錄的弱先驗開始；不會默默沿用後驗分布。",
    ]
    limitations = "".join(
        f"<li>{_bi(item, limitations_zh[index])}</li>"
        for index, item in enumerate(metrics["limitations"])
    )
    repository_url = "https://github.com/leonlaiyc/coupon-experiment-decision-framework"
    practical = metrics["policy"]["minimum_practical_lift_pp"]
    effectiveness_title_zh = f"{selected} 自 D7 起持續通過實務提升門檻"
    economics_title_zh = f"{selected} 的成熟淨收入證據具潛力"
    category_title_zh = f"{category_source} 的品類證據促成定向後續實驗"

    return f"""<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Leon Lai · 貝葉斯成長實驗作品集</title>
<meta name="description" content="以模擬電商資料串接快速貝葉斯決策、早期風險與滾動經濟效益的成長實驗系統。">
<meta name="author" content="Leon Lai">
<meta name="theme-color" content="#122038">
<meta property="og:title" content="Leon Lai · Bayesian Growth Experiment Portfolio">
<meta property="og:description" content="Fast D7-D14 growth decisions with behavioral risk context and background economics calibration.">
<meta property="og:type" content="website">
<meta property="og:url" content="https://leonlaiyc.github.io/coupon-experiment-decision-framework/">
<link rel="canonical" href="https://leonlaiyc.github.io/coupon-experiment-decision-framework/">
<link rel="icon" type="image/svg+xml" href="favicon.svg">
<style>
:root{{--ink:#17243d;--muted:#607089;--paper:#f4f7f9;--card:#fff;--teal:#146b8c;--green:#16705a;--amber:#9a5b15;--line:#dce3eb;--navy:#122038}}
*{{box-sizing:border-box}}html{{scroll-behavior:smooth;overflow-x:hidden}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 system-ui,-apple-system,Segoe UI,sans-serif;overflow-x:hidden}}
a{{color:#0b607f}}a:focus-visible{{outline:3px solid #d78920;outline-offset:3px}}.wrap{{width:min(1160px,calc(100% - 32px));margin:auto}}
header{{background:var(--navy);color:white;padding:24px 0 58px}}.eyebrow,.kicker,.meta{{font-size:.76rem;letter-spacing:.1em;text-transform:uppercase;font-weight:800;color:#72c1d6}}
.site-brand{{display:flex;align-items:center;justify-content:space-between;padding-bottom:46px;gap:20px}}.brand{{display:inline-flex;align-items:center;gap:12px;color:white;text-decoration:none}}.brand-mark{{display:grid;place-items:center;width:44px;height:44px;border:1px solid #49617d;border-radius:11px;color:#72c1d6;font-weight:900;letter-spacing:-.08em}}.brand-copy strong,.brand-copy small{{display:block}}.brand-copy small{{color:#9fb4c8;font-size:.75rem}}.brand-actions{{display:flex;align-items:center;gap:16px}}.brand-role{{color:#9fb4c8;font-size:.82rem;text-transform:uppercase;letter-spacing:.08em}}.language-switcher{{display:flex;padding:3px;background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.14);border-radius:999px}}.language-switcher button{{min-width:36px;padding:6px 9px;color:rgba(255,255,255,.62);background:none;border:0;border-radius:999px;cursor:pointer;font-size:.68rem;font-weight:800}}.language-switcher button[aria-pressed="true"]{{color:var(--navy);background:#f2b84b}}.language-announcer{{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}}
h1{{font-size:clamp(2.35rem,6vw,4.9rem);line-height:1.02;max-width:980px;margin:.18em 0}}h2{{font-size:clamp(1.75rem,4vw,2.6rem);line-height:1.15;margin:0 0 .35em}}h3{{margin:.15em 0 .45em}}.lede{{font-size:1.18rem;max-width:820px;color:#d7e4ee}}
.chips,.links{{display:flex;flex-wrap:wrap;gap:10px;margin-top:22px}}.chip{{padding:7px 11px;border:1px solid #49617d;border-radius:999px;color:#d8e8f1;font-size:.84rem}}.links a{{color:#b9e7f3;font-weight:700;margin-right:14px}}
.hero-grid,.experiment-grid,.fast-grid,.durability-grid{{display:grid;gap:16px}}.hero-grid{{grid-template-columns:repeat(3,1fr);margin-top:34px}}.hero-stat{{border-top:1px solid #4b5d76;padding-top:12px}}.hero-stat strong{{display:block;font-size:1.55rem}}
main section{{padding:64px 0;border-bottom:1px solid var(--line)}}.section-head{{max-width:790px;margin-bottom:28px}}figure{{margin:24px 0 0;background:white;border:1px solid var(--line);border-radius:14px;padding:14px}}figure img{{display:block;width:100%;height:auto}}figcaption,.note{{color:var(--muted);font-size:.9rem;padding:8px 6px 0}}
.fast-grid,.durability-grid{{grid-template-columns:repeat(3,1fr)}}.fast-card,.durability-card,.experiment-card{{background:white;border:1px solid var(--line);border-radius:14px;padding:20px}}.fast-card h3{{color:var(--teal)}}.fast-read{{display:grid;grid-template-columns:auto 1fr;column-gap:12px;border-top:1px solid var(--line);padding:10px 0}}.fast-read span{{font-weight:800;color:var(--teal)}}.fast-read small{{grid-column:2;color:var(--muted)}}.modifier{{display:grid;gap:4px;border-top:1px solid var(--line);padding-top:12px;color:var(--muted);font-size:.87rem}}.modifier strong{{color:var(--ink);margin-bottom:2px}}.scope{{border-left:3px dashed var(--amber);padding-left:10px}}.durability-card{{border-top:5px solid var(--amber)}}.durability-card.held{{border-top-color:var(--green)}}.durability-card .action{{color:#684616}}.finding{{background:var(--navy);color:white;border-radius:14px;padding:24px;margin:28px 0}}.finding h3{{font-size:1.45rem}}.finding p{{color:#d7e4ee}}
.experiment-grid{{grid-template-columns:repeat(3,1fr)}}.experiment-card .meta{{color:var(--teal)}}dl{{margin:16px 0}}dl div{{border-top:1px solid var(--line);padding:9px 0}}dt{{font-size:.75rem;text-transform:uppercase;color:var(--muted);font-weight:700}}dd{{margin:2px 0}}.human{{border-left:3px dashed var(--amber);padding-left:10px;color:#684616}}
.category-summary{{display:grid;gap:0;background:white;border:1px solid var(--line);border-radius:14px;overflow:hidden;margin-top:24px}}.category-row{{display:grid;grid-template-columns:90px 1.5fr 125px 1fr;gap:14px;padding:16px 18px;border-top:1px solid var(--line);align-items:start}}.category-row:first-child{{border-top:0}}.category-row>strong{{font-size:.75rem;text-transform:uppercase;color:var(--teal)}}details.method-details{{background:white;border:1px solid var(--line);border-radius:14px;padding:0 20px}}details.method-details summary{{cursor:pointer;font-weight:800;padding:18px 0}}details.method-details .details-body{{padding:0 0 18px}}.pipeline{{font:14px/1.7 ui-monospace,SFMono-Regular,Consolas,monospace;background:var(--navy);color:#e8eef5;padding:18px;border-radius:10px;white-space:normal}}footer{{padding:36px 0;color:var(--muted)}}
@media(max-width:850px){{.hero-grid,.experiment-grid,.fast-grid,.durability-grid{{grid-template-columns:1fr}}.category-row{{grid-template-columns:90px 1fr}}}}
@media(max-width:620px){{.site-brand{{align-items:flex-start}}.brand-actions{{gap:8px}}.brand-role{{display:none}}}}
@media(max-width:520px){{header{{padding:18px 0 48px}}.site-brand{{padding-bottom:34px}}main section{{padding:44px 0}}.wrap{{width:min(100% - 22px,1160px)}}.category-row{{grid-template-columns:1fr;gap:5px}}figure{{padding:8px}}h1{{font-size:2.3rem}}}}
</style></head><body>
<header id="top"><div class="wrap"><div class="site-brand"><a class="brand" href="#top" aria-label="Leon Lai 作品集首頁" data-i18n-aria-en="Leon Lai portfolio home" data-i18n-aria-zh="Leon Lai 作品集首頁"><span class="brand-mark" aria-hidden="true">LL</span><span class="brand-copy"><strong>Leon Lai</strong><small>{_bi('Growth Analytics Portfolio', '成長分析作品集')}</small></span></a><div class="brand-actions"><span class="brand-role">{_bi('Senior Data Analyst · Marketing', '資深資料分析師 · 行銷')}</span><div class="language-switcher" role="group" aria-label="語言" data-i18n-aria-en="Language" data-i18n-aria-zh="語言"><button type="button" data-lang="zh" aria-pressed="true">中</button><button type="button" data-lang="en" aria-pressed="false">EN</button></div></div></div><div class="eyebrow">LEON LAI · BAYESIAN GROWTH EXPERIMENT PORTFOLIO</div><h1>{_bi('You do not have to wait 30 days to make the next move.', '不必等滿 30 天，才能做出下一步決策。')}</h1>
<p class="lede"><strong>{_bi('By D7 to D14, the team gets an actionable decision state, how much to trust it, and the specific reason to keep the rollout narrow.', '到了 D7 至 D14，團隊便能取得可行動的決策狀態、可信程度，以及需要維持小範圍推進的具體原因。')}</strong> {_bi('Long-term economics continue in the background and sharpen the next fast decision.', '長期經濟效益在背景持續成熟，並改善下一次快速決策。')}</p>
<div class="chips"><span class="chip">{_bi('Simulated deterministic data', '固定種子模擬資料')}</span><span class="chip">SQL</span><span class="chip">Python</span><span class="chip">{_bi('Bayesian experimentation', '貝葉斯實驗')}</span><span class="chip">{_bi('E-commerce growth analytics', '電商成長分析')}</span></div>
<nav class="links" aria-label="專案連結" data-i18n-aria-en="Project links" data-i18n-aria-zh="專案連結"><a href="{repository_url}">GitHub</a><a href="{repository_url}/blob/main/sql/build_experiment_analysis.sql">{_bi('SQL analysis', 'SQL 分析')}</a><a href="data/stakeholder_metrics.json">{_bi('Stakeholder JSON', '利害關係人 JSON')}</a></nav>
<div class="hero-grid"><div class="hero-stat"><span>{_bi('Actionable first read', '首次可行動讀數')}</span><strong>D7</strong></div><div class="hero-stat"><span>{_bi('D7 proceed candidates', 'D7 可推進候選')}</span><strong>{d7_proceed_count} / {len(registry)}</strong></div><div class="hero-stat"><span>{_bi('D14 decisions narrowed by risk', 'D14 因風險而縮小範圍')}</span><strong>{d14_limited_count} / {len(registry)}</strong></div></div></div></header>
<main>
<section id="fast-decision"><div class="wrap"><div class="section-head"><div class="kicker">1 · {_bi('The fast decision', '快速決策')}</div><h2>{_bi('Act at D7 to D14—not after a 30-day wait.', '在 D7 至 D14 行動，而不是等滿 30 天。')}</h2><p>{_bi('The conversion read answers whether the offer is promising enough to move, too uncertain to call, or unlikely to help. The D14 behavioral modifier then shows whether a promising move should stay narrow.', '轉換讀數判斷優惠是否值得推進、仍不確定，或不太可能有效；D14 行為修正再判斷有潛力的方案是否應維持小範圍。')}</p></div><div class="fast-grid">{''.join(fast_decision_cards)}</div><p class="note"><strong>{_bi(EARLY_DISCLAIMER + '.', 'D14 起可用——屬於信心修正，不是長期預測。')}</strong> {_bi('The purchase-timing comparison is among purchasers and is descriptive, not a causal treatment effect or an individual label.', '購買時點比較僅限購買者，屬描述性診斷，不是因果處置效果或個人標籤。')}</p><h3>{_bi(metrics['chart_titles']['effectiveness'], effectiveness_title_zh)}</h3><figure><img src="assets/chart_01_bayesian_effectiveness.svg" alt="Sequential conversion evidence available at D7, D14, D21, and D30."><figcaption><strong>{_bi('Decision supported:', '支援的決策：')}</strong> {_bi('proceed, keep collecting, or stop based on conversion evidence; the D14 modifier determines whether proceeding should stay limited in scope.', '依轉換證據決定推進、繼續收集或停止；D14 修正決定推進時是否應限制範圍。')}</figcaption></figure></div></section>
<section id="system"><div class="wrap"><div class="section-head"><div class="kicker">2 · {_bi('Two clocks', '雙時鐘')}</div><h2>{_bi('The fast track launches the next test while value keeps maturing underneath.', '快速軌啟動下一個測試，價值則在背景持續成熟。')}</h2><p>{_bi('Solid arrows are automated evidence steps. Dashed arrows are human choices about offer size, targeting, and rollout. The slow track feeds future calibration; it is not a launch dependency.', '實線箭頭是自動化證據步驟；虛線箭頭是針對優惠額度、定向與推廣的人工選擇。慢速軌用於未來校準，不是啟動下一實驗的依賴。')}</p></div><figure><img src="assets/decision_loop.svg" alt="Fast D7 and D14 decision track above a slower background economics calibration track."><figcaption><strong>{_bi('Decision supported:', '支援的決策：')}</strong> {_bi('when the next experiment can launch, what is computed automatically, and where human judgment changes the business intervention.', '下一個實驗何時能啟動、哪些項目自動計算，以及人工判斷在哪裡改變商業介入。')}</figcaption></figure></div></section>
<section id="iteration"><div class="wrap"><div class="section-head"><div class="kicker">3 · {_bi('Fast iteration in practice', '快速迭代實務')}</div><h2>{_bi('Three experiments launched on a roughly two-week cadence.', '三個實驗以約兩週的節奏依序啟動。')}</h2><p>{_bi('EXP-002 launched at calendar D15 using only EXP-001 evidence through D14. EXP-003 launched at calendar D30 using only EXP-002 evidence through its D14 checkpoint. Later outcomes were not available to those choices.', 'EXP-002 於日曆 D15 啟動，只使用 EXP-001 截至 D14 的證據；EXP-003 於日曆 D30 啟動，只使用 EXP-002 截至 D14 的證據。當時的決策無法看到後續結果。')}</p></div><figure><img src="assets/experiment_iteration.svg" alt="Three overlapping experiments with D14 evidence boundaries and background economics checkpoints."><figcaption><strong>{_bi('Decision supported:', '支援的決策：')}</strong> {_bi('launch timing for the next test, with the known-at-that-moment boundary made explicit.', '下一個測試的啟動時點，並明確標示「當下已知」的資訊邊界。')}</figcaption></figure><div class="experiment-grid">{''.join(experiment_cards)}</div></div></section>
<section id="economics"><div class="wrap"><div class="section-head"><div class="kicker">4 · {_bi('Background calibration', '背景校準')}</div><h2>{_bi('The later read tells us whether the fast signal deserved trust.', '後續讀數檢驗快速訊號是否值得信任。')}</h2><p>{_bi("It does not block today's experiment decision. It improves the next decision by showing which early patterns translated into durable net revenue.", '它不阻擋今天的實驗決策，而是顯示哪些早期型態轉化為持久淨收入，藉此改善下一次決策。')}</p></div><div class="finding"><h3>{_bi('Headline finding', '核心發現')}</h3><p>{_bi('EXP-001 and EXP-002 showed strong short-term conversion, but their D180 economic intervals still crossed zero. EXP-003—after narrowing the offer to apparel and grocery—held up on both conversion and net revenue.', 'EXP-001 與 EXP-002 的短期轉換強勁，但 D180 經濟效益區間仍跨越零；EXP-003 將優惠縮小至服飾與生鮮雜貨後，轉換與淨收入皆獲得支持。')}</p><strong>{_bi('Recommended human action: narrowly scale EXP-003; do not broadly scale EXP-001 or EXP-002.', '建議人工決策：小範圍推廣 EXP-003；不要廣泛推廣 EXP-001 或 EXP-002。')}</strong></div><div class="durability-grid">{''.join(durability_cards)}</div><h3>{_bi(metrics['chart_titles']['economics'], economics_title_zh)}</h3><figure><img src="assets/chart_02_rolling_economics.svg" alt="Background net-revenue calibration at D30, D60, D90, and D180."><figcaption><strong>{_bi('Decision supported:', '支援的決策：')}</strong> {_bi('whether to broaden, keep narrow, or revise the offer in future cycles—not whether the next experiment may launch today.', '未來週期中應擴大、維持小範圍或修改優惠，而不是判斷今天能否啟動下一實驗。')}</figcaption></figure></div></section>
<section id="categories"><div class="wrap"><div class="section-head"><div class="kicker">5 · {_bi('Category action', '品類行動')}</div><h2>{_bi(metrics['chart_titles']['category'], category_title_zh)}</h2><p>{_bi('At D14, category evidence prioritizes what to test next; after value matures, it informs selective rollout review. It is exploratory evidence, not automatic authorization.', 'D14 的品類證據用來排定下一步測試優先順序；價值成熟後，再用於審視選擇性推廣。這是探索性證據，不是自動授權。')}</p></div><figure><img src="assets/chart_03_category_opportunity.svg" alt="Category evidence for next-test selection and later rollout review."><figcaption><strong>{_bi('Decision supported:', '支援的決策：')}</strong> {_bi('which categories deserve the next test now, and which deserve selective rollout review after economics mature.', '哪些品類現在值得進入下一個測試，以及經濟效益成熟後哪些品類值得審視選擇性推廣。')}</figcaption></figure><div class="category-summary">{category_summary}</div></div></section>
<section id="data"><div class="wrap"><div class="section-head"><div class="kicker">{_bi('Data & SQL', '資料與 SQL')}</div><h2>{_bi('One experiment-aware analytical spine.', '一條具實驗識別能力的分析主幹。')}</h2><p>{_bi('Distinct cohorts flow through normalized users, exposures, events, orders, and redemptions. Reusable DuckDB SQL produces horizon-specific assigned-user outputs across all experiments.', '不同實驗群組流經正規化的使用者、曝光、事件、訂單與兌換表；可重用的 DuckDB SQL 為所有實驗產生各觀察期、以分派使用者為分母的輸出。')}</p></div><div class="pipeline">Scenario config → normalized raw tables → experiment-aware SQL → SQL/Python parity → Bayesian snapshots + rolling economics → learning ledger → stakeholder evidence</div></div></section>
<section id="method"><div class="wrap"><details class="method-details"><summary>{_bi('Methodology & limitations', '方法與限制')}</summary><div class="details-body"><h2>{_bi('Credibility supports the decision story—it does not lead it.', '可信度支撐決策故事，但不搶走主角。')}</h2><p>{_bi(f'The primary decision engine uses independent Beta(1,1) priors, a configurable {practical:.1f}pp business threshold, normalized event-level SQL, and deterministic SQL/Python reconciliation. SRM remains a separate assignment-integrity check.', f'主要決策引擎採用獨立 Beta(1,1) 先驗、可設定的 {practical:.1f}pp 商業門檻、正規化事件層級 SQL，以及可重現的 SQL/Python 對帳；SRM 則維持為獨立的分派完整性檢查。')}</p><ul>{limitations}</ul></div></details></div></section>
</main><footer><div class="wrap">Leon Lai · {_bi('Bayesian Growth Experiment Portfolio · illustrative simulated data only.', '貝葉斯成長實驗作品集 · 僅使用示範性模擬資料。')}</div></footer><div class="language-announcer" aria-live="polite" aria-atomic="true"></div>
<script>
const languageButtons = [...document.querySelectorAll('[data-lang]')];
const announcer = document.querySelector('.language-announcer');
const metaDescription = document.querySelector('meta[name="description"]');
const pageCopy = {{
  zh: {{ title: 'Leon Lai · 貝葉斯成長實驗作品集', description: '以模擬電商資料串接快速貝葉斯決策、早期風險與滾動經濟效益的成長實驗系統。', changed: '已切換為繁體中文' }},
  en: {{ title: 'Leon Lai · Bayesian Growth Experiment Portfolio', description: 'A simulated e-commerce growth experiment system connecting fast Bayesian decisions, early risk, and rolling economics.', changed: 'Language changed to English' }}
}};
function applyLanguage(language, announce = true) {{
  const selectedLanguage = language === 'en' ? 'en' : 'zh';
  const copy = pageCopy[selectedLanguage];
  document.documentElement.lang = selectedLanguage === 'zh' ? 'zh-Hant' : 'en';
  document.title = copy.title;
  metaDescription.setAttribute('content', copy.description);
  document.querySelectorAll('[data-i18n-en][data-i18n-zh]').forEach((element) => {{
    element.textContent = selectedLanguage === 'zh' ? element.dataset.i18nZh : element.dataset.i18nEn;
  }});
  document.querySelectorAll('[data-i18n-aria-en][data-i18n-aria-zh]').forEach((element) => {{
    element.setAttribute('aria-label', selectedLanguage === 'zh' ? element.dataset.i18nAriaZh : element.dataset.i18nAriaEn);
  }});
  languageButtons.forEach((button) => button.setAttribute('aria-pressed', String(button.dataset.lang === selectedLanguage)));
  try {{ localStorage.setItem('leon-portfolio-language', selectedLanguage); }} catch (error) {{ /* Storage may be unavailable in privacy mode. */ }}
  if (announce) announcer.textContent = copy.changed;
}}
languageButtons.forEach((button) => button.addEventListener('click', () => applyLanguage(button.dataset.lang)));
let storedLanguage = 'zh';
try {{ storedLanguage = localStorage.getItem('leon-portfolio-language') === 'en' ? 'en' : 'zh'; }} catch (error) {{ /* Keep Chinese default. */ }}
applyLanguage(storedLanguage, false);
</script></body></html>"""


def write_html(metrics: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(metrics), encoding="utf-8")


def render_readme(metrics: dict[str, Any]) -> str:
    selected = metrics["selected_experiment_id"]
    latest = next(
        row
        for row in metrics["snapshots"]
        if row["experiment_id"] == selected and row["snapshot_day"] == 30
    )
    mature = next(
        row
        for row in metrics["rolling_economics"]
        if row["experiment_id"] == selected and row["horizon_day"] == 180
    )
    return f"""# Bayesian Growth Experiment Decision Framework

A reproducible, simulated e-commerce experimentation system for making fast
decisions without mistaking short-term conversion lift for durable value.

## Business problem

A coupon can increase short-term conversion through genuine incremental demand,
pulled-forward demand, or discount-dependent behavior. This project therefore
does not treat conversion lift as the final rollout answer and does not claim to
identify individual users causally.

## Operating model

The framework runs two clocks:

- **Fast operating loop:** D7 / D14 / D21 / D30 Bayesian conversion updates,
  Day-14 behavioral risk diagnostics, a provisional evidence state, and a human
  decision about the next experiment.
- **Slow calibration loop:** D30 / D60 / D90 / D180 Bayesian assigned-user
  economics that test whether short-term decisions translated into durable value.

The slow loop does not block the fast loop. EXP-002 launches after EXP-001 D14,
and EXP-003 launches after EXP-002 D14, while earlier cohorts continue maturing.

## Why Bayesian

Instead of centering the stakeholder decision on rejection of a null hypothesis,
the primary engine estimates decision-relevant quantities such as
`P(treatment > control)` and `P(lift > minimum practical lift)`.

Each experiment starts with independent `Beta(1, 1)` priors. The illustrative
policy requires at least {metrics['policy']['minimum_users_per_arm']} assigned users per arm and uses a configurable
minimum practical lift of {metrics['policy']['minimum_practical_lift_pp']:.1f} percentage point. These are scenario settings,
not universal statistical thresholds. SRM remains a separate randomization and
instrumentation quality check.

## Current simulated output

For {selected} at D30:

- Posterior mean conversion lift: {_pp(latest['posterior_mean_lift_pp'])}
- 95% credible interval: {_pp(latest['credible_interval_low_pp'])} to {_pp(latest['credible_interval_high_pp'])}
- P(lift > practical threshold): {_pct(latest['prob_lift_gt_practical'])}
- Evidence state: **{latest['decision_state']}**

At D180, posterior mean delta net revenue per assigned user is
{_money(mature['delta_net_revenue_per_user'])}, with P(delta > 0) of
{_pct(mature['prob_net_revenue_gt_zero'])}. Net revenue is not profit or ROI.

## Experiment program

| Experiment | Launch | Strategy | Evidence source for next design |
|---|---:|---|---|
| EXP-001 Broad Coupon | D0 | $10 broad offer | Its D14 evidence informs EXP-002 |
| EXP-002 Offer Refinement | D15 | $7 broad offer | Its D14 evidence informs EXP-003 |
| EXP-003 Targeting Refinement | D30 | $7 apparel + grocery offer | Ongoing selective-rollout review |

Prior results influence hypotheses and human choices, not the next experiment's
prior. Temporal checks prevent a design from citing evidence unavailable at its
launch time.

## Analytical architecture

1. Scenario configuration and coherent potential first-purchase timing DGP
2. Normalized users, experiment exposures, web events, orders, redemptions
3. Reusable experiment-aware DuckDB SQL with horizon reconciliation
4. Beta-Binomial sequential conversion posteriors
5. Day-14 quality, discount-dependency, and purchaser-conditioned borrowed-risk diagnostics
6. Bayesian bootstrap rolling economics using all assigned users
7. Category evidence for next-test prioritization and mature calibration
8. Auditable experiment learning ledger and generated stakeholder Demo

## Run

```bash
# macOS / Linux
python scripts/build_portfolio.py

# Windows on the documented local environment
py scripts/build_portfolio.py

py -m pytest -q
```

The build regenerates the simulated cohorts, normalized tables, SQL outputs,
Bayesian artifacts, diagrams, charts, stakeholder JSON, Demo, and this summary.

## Data and SQL

- `sql/build_experiment_analysis.sql` reads normalized users, exposures, events,
  orders, and redemptions and emits one row per assigned user per experiment.
- `sql/category_experiment_readout.sql` reuses that assigned-user output.
- SQL/Python parity covers experiment and arm counts, D7/D14/D21/D30 conversion,
  D30/D60/D90/D180 economics, and category sample sizes.

## Critical limitations

- All data and the three-experiment operating sequence are deterministic simulation.
- Priors, thresholds, DGP parameters, and business actions are illustrative.
- Early behavioral signals are risk screens, not future-LTV predictions.
- Borrowed-risk comparisons condition on purchasers and are descriptive, not causal.
- Category analysis is exploratory and retains multiplicity concerns.
- Bayesian probabilities depend on model and prior assumptions.
- No individual causal classification, production deployment, profit, ROI, or
  contribution-margin model is claimed.

## Demo

Open the generated [portfolio Demo](docs/index.html) or inspect the
[stakeholder metrics](docs/data/stakeholder_metrics.json).
"""


def write_readme(metrics: dict[str, Any], path: Path) -> None:
    path.write_text(render_readme(metrics), encoding="utf-8")
