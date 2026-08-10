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
            "All data is reproducible simulation generated with a fixed seed and contains no proprietary information from any specific company.",
            "The Beta(1,1) prior and 1.0pp threshold are configured for this business scenario, not universal statistical standards.",
            "Posterior distributions depend on the prior choice, decision threshold, and cohort structure of the simulated batches.",
            "Early behavioral indicators are risk-warning screens, not individual-level predictions or causal inference.",
            "Purchase-timing comparisons among purchasers are descriptive diagnostics, not causal treatment effects.",
            "Category breakdowns are exploratory data analysis; Bayesian inference does not automatically replace multiple-testing adjustment.",
            "Net revenue is gross revenue minus discount cost; it is not company net profit or contribution margin.",
            "The multi-experiment sequence simulates an operating scenario as a PoC, not a production deployment.",
            "Each independent experiment resets to the baseline weak prior, avoiding unintended inheritance of an earlier posterior.",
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
    practical = metrics["policy"]["minimum_practical_lift_pp"]

    snapshots_by_key = {
        (row["experiment_id"], row["snapshot_day"]): row for row in snapshots
    }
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
            else "目前沒有額外的風險訊號需要限制推廣範圍。"
        )
        fast_decision_cards.append(
            f"""<article class="fast-card"><div class="meta">{experiment_id} · {_bi(row['experiment_name'], experiment_names_zh[experiment_id])}</div>
            <h3>{_bi(decision_en, decision_zh[d14['decision_state']])}</h3>
            <div class="fast-read"><span>D7</span><strong>{_bi(_pp(d7['posterior_mean_lift_pp']), f"{d7['posterior_mean_lift_pp']:+.2f} 個百分點")}</strong><small>{_bi(f'Probability lift exceeds {practical:g}pp', f'提升超過 {practical:g} 個百分點的機率')} {_pct(d7['prob_lift_gt_practical'])}</small></div>
            <div class="fast-read"><span>D14</span><strong>{_bi(_pp(d14['posterior_mean_lift_pp']), f"{d14['posterior_mean_lift_pp']:+.2f} 個百分點")}</strong><small>{_bi(f'Probability lift exceeds {practical:g}pp', f'提升超過 {practical:g} 個百分點的機率')} {_pct(d14['prob_lift_gt_practical'])}</small></div>
            <div class="modifier"><strong>{_bi('D14 risk check', 'D14 風險檢查')}</strong>
            <span>{_bi('Customer quality', '顧客品質')}：{_bi(early['quality_flag'], flag_zh[early['quality_flag']])}</span>
            <span>{_bi('Discount sensitivity', '折扣敏感度')}：{_bi(early['discount_dependency_flag'], flag_zh[early['discount_dependency_flag']])}</span>
            <span>{_bi('Purchase timing', '購買時點')}：{_bi(early['borrowed_risk_flag'], flag_zh[early['borrowed_risk_flag']])}</span></div>
            <p class="scope"><strong>{_bi('Recommended action:', '建議行動：')}</strong> {_bi(scope_en, scope_zh)}</p></article>"""
        )
        durable = d180["net_credible_interval_low"] > 0
        result_en = "Held up" if durable else "Durable economics not established"
        result_zh = "長期效益成立" if durable else "長期效益仍不確定"
        action_en = "Scale the targeted design narrowly." if durable else "Do not broadly scale this design."
        action_zh = "小範圍推廣此定向方案。" if durable else "不要廣泛推廣此方案。"
        durability_cards.append(
            f"""<article class="durability-card {'held' if durable else 'uncertain'}"><div class="meta">{experiment_id} · {_bi('D180 result', 'D180 結果')}</div>
            <h3>{_bi(result_en, result_zh)}</h3>
            <p><strong>{_money(d180['delta_net_revenue_per_user'])}</strong> {_bi('net revenue per assigned user', '人均淨收入')}</p>
            <p>{_bi('95% Bayesian credible interval', '95% 貝葉斯可信區間')} {_money(d180['net_credible_interval_low'])} {_bi('to', '至')} {_money(d180['net_credible_interval_high'])}</p>
            <p class="action"><strong>{_bi('Recommended action:', '建議行動：')}</strong> {_bi(action_en, action_zh)}</p></article>"""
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
            <div><dt>{_bi('Data available at the time', '當時可用資料')}</dt><dd>{_bi(known_en, known_zh)}</dd></div></dl>
            <p class="human"><strong>{_bi('Next adjustment:', '下一步調整：')}</strong> {_bi(row['human_decision'], human_decision_zh[experiment_id])}</p>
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
    <div class="category-head"><strong>{_bi('Category', '品類')}</strong><strong>{_bi('Performance', '數據表現')}</strong><strong>{_bi('Recommended action', '建議行動')}</strong></div>
    <div class="category-row"><strong>{_bi(category_names(rollout, language="en"), category_names(rollout, language="zh"))}</strong><span>{_bi('Conversion-positive; long-term economics promising.', '轉換率正向，長期經濟效益具潛力。')}</span><span>{_bi('Prioritize a selective rollout.', '優先擴展：可考慮選擇性推廣。')}</span></div>
    <div class="category-row"><strong>{_bi(category_names(non_positive, language="en"), category_names(non_positive, language="zh"))}</strong><span>{_bi('Conversion-positive; long-term net revenue non-positive.', '轉換率提升，但長期淨收入為負。')}</span><span>{_bi('Redesign the offer before expanding.', '重新設計：擴大前先調整優惠結構。')}</span></div>
    <div class="category-row"><strong>{_bi(category_names(uncertain, language="en"), category_names(uncertain, language="zh"))}</strong><span>{_bi('Conversion-positive; long-term economics uncertain.', '轉換率提升，但長期效益仍不確定。')}</span><span>{_bi('Keep the current scope and continue measuring.', '持續觀測：維持現有規模，不盲目擴大。')}</span></div>"""

    limitations_zh = [
        "全數數據皆為設定固定種子（Fixed Seed）之可重現模擬資料，未包含任何特定企業之專有機密。",
        "Beta(1,1) 先驗與 1.0 pp 門檻係為此商業情境設定，非通用統計標準。",
        "後驗機率分佈取決於先驗選擇、決策門檻與模擬批次的群組結構。",
        "早期行為指標僅作為風險預警篩檢，非個體層級之預測或因果推論。",
        "不同買家間的購買時點比較屬於描述性診斷，非因果處置效果（Causal Treatment Effect）。",
        "品類拆解屬於探索性數據分析（EDA）；採用貝葉斯推論不自動替代多重比較（Multiple Testing）修正。",
        "人均淨收入定義為總收入扣除折扣成本，不直接等同於公司財務之淨利潤或邊際毛利。",
        "多序列實驗設計旨在模擬營運情境，代表 PoC 驗證而非正式生產環境部署。",
        "各獨立實驗皆回歸基準弱先驗重置，避免無意識繼承舊實驗之後驗分佈。",
    ]
    limitations = "".join(
        f"<li>{_bi(item, limitations_zh[index])}</li>"
        for index, item in enumerate(metrics["limitations"])
    )
    repository_url = "https://github.com/leonlaiyc/coupon-experiment-decision-framework"
    economics_title_zh = f"三輪實驗中，僅 {selected} 的 D180 人均淨收入區間高於零"
    category_title_zh = f"{category_source} 的品類證據促成定向後續實驗"

    return f"""<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Leon Lai · 貝葉斯成長實驗作品集</title>
<meta name="description" content="以模擬電商資料串接快速貝葉斯決策、早期風險與滾動經濟效益的成長實驗系統。">
<meta name="author" content="Leon Lai">
<meta name="theme-color" content="#062d30">
<meta property="og:title" content="Leon Lai · Bayesian Growth Experiment Portfolio">
<meta property="og:description" content="Fast D7-D14 growth decisions with behavioral risk context and background economics calibration.">
<meta property="og:type" content="website">
<meta property="og:url" content="https://leonlaiyc.github.io/coupon-experiment-decision-framework/">
<link rel="canonical" href="https://leonlaiyc.github.io/coupon-experiment-decision-framework/">
<link rel="icon" type="image/svg+xml" href="favicon-l.svg">
<style>
:root{{--paper:#f5f0e6;--paper-deep:#e9e1d2;--card:#fbf8f1;--ink:#0a2f32;--muted:#506366;--teal:#0b6865;--teal-bright:#15a39a;--teal-pale:#d9ece6;--night:#062d30;--night-deep:#031f22;--coral:#ff6848;--amber:#e7ad3c;--green:#0b6865;--line:rgba(10,47,50,.17);--line-light:rgba(255,255,255,.18);--display:"Arial Narrow","Roboto Condensed","Noto Sans TC",sans-serif;--body:Inter,"Segoe UI","Noto Sans TC",system-ui,sans-serif;--mono:"Cascadia Code","SFMono-Regular",Consolas,monospace}}
*{{box-sizing:border-box}}html{{scroll-behavior:smooth;overflow-x:hidden}}body{{margin:0;color:var(--ink);background:radial-gradient(circle at 9% 5%,rgba(231,173,60,.12),transparent 26rem),linear-gradient(90deg,transparent 0 4.1%,rgba(10,47,50,.08) 4.1% calc(4.1% + 1px),transparent calc(4.1% + 1px)),var(--paper);font:16px/1.65 var(--body);overflow-x:hidden;text-rendering:optimizeLegibility}}body::before{{position:fixed;z-index:-1;inset:0;background-image:radial-gradient(rgba(10,47,50,.17) .7px,transparent .7px);background-size:22px 22px;mask-image:linear-gradient(90deg,transparent 0 76%,black 92%);content:"";pointer-events:none}}
a{{color:var(--teal)}}a:focus-visible{{outline:3px solid var(--amber);outline-offset:3px}}.wrap{{width:min(1160px,calc(100% - 32px));margin:auto}}
header{{background:linear-gradient(135deg,rgba(21,163,154,.08),transparent 45%),var(--night);color:white;padding:24px 0 64px}}.eyebrow,.meta{{font:800 .78rem/1.4 var(--mono);letter-spacing:.1em;text-transform:uppercase;color:var(--teal-bright)}}.kicker{{font:900 1.05rem/1.4 var(--body);letter-spacing:.12em;text-transform:uppercase;color:var(--teal)}}
.site-brand{{display:flex;align-items:center;justify-content:space-between;padding-bottom:48px;gap:20px}}.brand{{display:inline-flex;align-items:center;gap:12px;color:white;text-decoration:none}}.brand-mark{{display:grid;place-items:center;width:42px;height:42px;color:var(--night);background:var(--amber);border:1px solid rgba(255,255,255,.38);border-radius:4px;font:900 1rem/1 var(--display)}}.brand-copy strong,.brand-copy small{{display:block}}.brand-copy small{{color:rgba(255,255,255,.62);font-size:.75rem}}.brand-actions{{display:flex;align-items:center;gap:16px}}.language-switcher{{display:flex;padding:3px;background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.14);border-radius:999px}}.language-switcher button{{min-width:36px;padding:6px 9px;color:rgba(255,255,255,.62);background:none;border:0;border-radius:999px;cursor:pointer;font-size:.68rem;font-weight:800}}.language-switcher button[aria-pressed="true"]{{color:var(--night);background:var(--amber)}}.language-announcer{{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}}
h1,h2,h3{{font-family:var(--display)}}h1{{font-size:clamp(2.65rem,6vw,5.75rem);font-weight:900;letter-spacing:-.065em;line-height:.98;max-width:1010px;margin:.18em 0}}h2{{font-size:clamp(2rem,4vw,3rem);font-weight:900;letter-spacing:-.04em;line-height:1.08;margin:0 0 .35em}}h3{{margin:.15em 0 .45em}}.lede{{font-size:1.18rem;max-width:850px;color:rgba(255,255,255,.78)}}
.chips,.links{{display:flex;flex-wrap:wrap;gap:10px;margin-top:22px}}.chip{{padding:7px 11px;border:1px solid rgba(255,255,255,.22);border-radius:999px;color:rgba(255,255,255,.78);font-size:.84rem}}.links a{{color:#a5ded7;font-weight:750;margin-right:14px}}
.experiment-grid,.fast-grid,.durability-grid,.indicator-guide{{display:grid;gap:16px}}.indicator-guide{{grid-template-columns:repeat(4,1fr);margin:0 0 30px}}.indicator-item{{background:rgba(217,236,230,.72);border:1px solid rgba(11,104,101,.12);border-radius:3px;padding:18px}}.indicator-item strong{{display:block;color:var(--teal);margin-bottom:5px}}.indicator-item span{{color:var(--muted);font-size:.9rem}}
main section{{padding:72px 0;border-bottom:1px solid var(--line)}}.section-head{{max-width:860px;margin-bottom:30px}}figure{{margin:24px 0 0;background:var(--card);border:1px solid var(--line);border-radius:4px;padding:14px;box-shadow:0 20px 55px rgba(5,34,36,.08)}}figure img{{display:block;width:100%;height:auto}}figcaption,.note{{color:var(--muted);font-size:.9rem;padding:10px 6px 0}}
.fast-grid,.durability-grid{{grid-template-columns:repeat(3,1fr)}}.fast-card,.durability-card,.experiment-card{{background:rgba(251,248,241,.92);border:1px solid var(--line);border-radius:3px;padding:21px}}.fast-card h3{{color:var(--teal)}}.fast-read{{display:grid;grid-template-columns:auto 1fr;column-gap:12px;border-top:1px solid var(--line);padding:10px 0}}.fast-read span{{font-weight:800;color:var(--teal)}}.fast-read small{{grid-column:2;color:var(--muted)}}.modifier{{display:grid;gap:4px;border-top:1px solid var(--line);padding-top:12px;color:var(--muted);font-size:.87rem}}.modifier strong{{color:var(--ink);margin-bottom:2px}}.scope{{border-left:3px dashed var(--amber);padding-left:10px}}.durability-card{{border-top:5px solid var(--amber)}}.durability-card.held{{border-top-color:var(--teal-bright)}}.durability-card .action{{color:#765716}}.finding{{background:linear-gradient(135deg,rgba(21,163,154,.08),transparent 45%),var(--night);color:white;border-radius:4px;padding:26px;margin:28px 0}}.finding h3{{font-size:1.55rem}}.finding p{{color:rgba(255,255,255,.76)}}
.experiment-grid{{grid-template-columns:repeat(3,1fr)}}.experiment-card .meta{{color:var(--teal)}}dl{{margin:16px 0}}dl div{{border-top:1px solid var(--line);padding:9px 0}}dt{{font-size:.75rem;text-transform:uppercase;color:var(--muted);font-weight:700}}dd{{margin:2px 0}}.human{{border-left:3px dashed var(--amber);padding-left:10px;color:#765716}}
.decision-map{{margin-top:30px;padding:28px;color:white;background:rgba(3,31,34,.92);border:1px solid var(--line-light);border-radius:4px}}.map-heading{{display:flex;align-items:center;gap:15px;margin-bottom:24px}}.map-heading>span{{display:grid;place-items:center;width:48px;height:48px;flex:0 0 auto;color:var(--night);background:var(--amber);font:900 .9rem/1 var(--mono)}}.map-heading div{{display:grid;gap:2px}}.map-heading small,.flow-zone>small,.decision-output>small,.long-track>small{{color:#dc9cff;font:850 .82rem/1.4 var(--mono);letter-spacing:.08em}}.map-heading h3{{margin:0;color:#fff8e9;font-size:clamp(1.55rem,3vw,2.35rem);letter-spacing:-.03em;line-height:1.04}}.decision-flow{{display:grid;grid-template-columns:minmax(145px,.72fr) auto minmax(360px,2.1fr) auto minmax(245px,1.25fr);gap:14px;align-items:stretch}}.map-arrow{{align-self:center;color:var(--coral);font:900 1.7rem/1 var(--display)}}.flow-input,.flow-zone,.decision-output{{padding:18px;background:rgba(255,255,255,.045);border:1px solid rgba(255,255,255,.17)}}.flow-input{{display:flex;flex-direction:column;justify-content:center;border-color:rgba(231,173,60,.62)}}.flow-input small{{color:var(--amber);font:850 .78rem/1.4 var(--mono);letter-spacing:.08em}}.flow-input strong{{margin:12px 0 5px;color:#fff8e9;font-size:1.3rem}}.flow-input span,.map-node span,.decision-node span{{color:rgba(255,255,255,.62);font-size:.88rem}}.flow-steps{{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;align-items:stretch;margin-top:16px}}.map-node{{display:flex;min-width:0;flex-direction:column;justify-content:space-between;padding:15px;background:#123b41;border:1px solid rgba(21,163,154,.65)}}.map-node strong{{color:#fff8e9;font-size:1rem;line-height:1.25}}.flow-steps .map-arrow{{font-size:1.25rem}}.decision-grid{{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:16px}}.decision-node{{display:flex;flex-direction:column;min-height:88px;padding:13px;background:#123b41;border:1px solid rgba(21,163,154,.58)}}.decision-node.accent{{border-color:var(--amber);box-shadow:inset 4px 0 0 var(--amber)}}.decision-node b{{color:#fff8e9;font:850 .78rem/1.3 var(--mono);overflow-wrap:anywhere}}.long-track{{display:grid;grid-template-columns:minmax(155px,1fr) repeat(4,auto) minmax(210px,1.2fr);gap:10px;align-items:center;margin-top:18px;padding:16px 18px;background:rgba(255,255,255,.035);border:1px solid rgba(255,255,255,.14)}}.long-track>small{{color:var(--teal-bright)}}.long-track span{{padding:9px 12px;text-align:center;color:#fff8e9;background:#123b41;border:1px solid rgba(21,163,154,.48);font:800 .8rem/1.25 var(--mono)}}.long-track .policy-output{{border-color:var(--amber)}}.map-legend{{margin:16px 0 0;color:rgba(255,255,255,.58);font-size:.88rem}}
.category-summary{{display:grid;gap:0;background:var(--card);border:1px solid var(--line);border-radius:3px;overflow:hidden;margin-top:24px}}.category-head,.category-row{{display:grid;grid-template-columns:1fr 1.6fr 1.4fr;gap:18px;padding:16px 18px;align-items:start}}.category-head{{background:var(--teal-pale);color:var(--teal);font-size:.76rem;text-transform:uppercase}}.category-row{{border-top:1px solid var(--line)}}.category-row>strong{{color:var(--ink)}}details.method-details{{background:var(--card);border:1px solid var(--line);border-radius:3px;padding:0 20px}}details.method-details summary{{cursor:pointer;font-weight:800;padding:18px 0}}details.method-details .details-body{{padding:0 0 18px}}footer{{padding:36px 0;color:var(--muted)}}
@media(max-width:980px){{.decision-flow{{grid-template-columns:1fr}}.decision-flow>.map-arrow{{transform:rotate(90deg);justify-self:center}}.long-track{{grid-template-columns:1fr 1fr 1fr}}}}
@media(max-width:850px){{.experiment-grid,.fast-grid,.durability-grid{{grid-template-columns:1fr}}.indicator-guide{{grid-template-columns:repeat(2,1fr)}}}}
@media(max-width:620px){{.site-brand{{align-items:flex-start}}.brand-actions{{gap:8px}}.flow-steps{{grid-template-columns:1fr}}.flow-steps>.map-arrow{{transform:rotate(90deg);justify-self:center}}.decision-grid,.long-track{{grid-template-columns:1fr}}}}
@media(max-width:520px){{header{{padding:18px 0 52px}}.site-brand{{padding-bottom:36px}}main section{{padding:50px 0}}.wrap{{width:min(100% - 22px,1160px)}}.indicator-guide{{grid-template-columns:1fr}}.category-head{{display:none}}.category-row{{grid-template-columns:1fr;gap:6px}}figure{{padding:8px}}h1{{font-size:2.55rem}}.decision-map{{padding:16px}}}}
</style></head><body>
<header id="top"><div class="wrap"><div class="site-brand"><a class="brand" href="#top" aria-label="Leon Lai 作品集首頁" data-i18n-aria-en="Leon Lai portfolio home" data-i18n-aria-zh="Leon Lai 作品集首頁"><span class="brand-mark" aria-hidden="true">L</span><span class="brand-copy"><strong>Leon Lai</strong><small>{_bi('Decision Systems & Architecture', '決策系統與架構')}</small></span></a><div class="brand-actions"><div class="language-switcher" role="group" aria-label="語言" data-i18n-aria-en="Language" data-i18n-aria-zh="語言"><button type="button" data-lang="zh" aria-pressed="true">中</button><button type="button" data-lang="en" aria-pressed="false">EN</button></div></div></div><div class="eyebrow">LEON LAI · BAYESIAN GROWTH EXPERIMENT PORTFOLIO</div><h1>{_bi('How can a team get decision-ready evidence within one to two weeks?', '一到兩週內，團隊要如何取得足以行動的決策資訊？')}</h1>
<p class="lede">{_bi('This framework uses D7 and D14 Bayesian evidence to assess experiment potential and risk sooner, shortening the iteration cycle while D180 net revenue continues to inform later strategy.', '這套框架利用 D7／D14 的貝葉斯證據，提早評估實驗潛力與風險，縮短迭代週期；D180 人均淨收入則持續追蹤，作為後續策略調整的依據。')}</p>
<div class="chips"><span class="chip">{_bi('E-commerce growth strategy', '電商增長策略')}</span><span class="chip">{_bi('Bayesian experiment design', '貝葉斯實驗設計')}</span><span class="chip">{_bi('D7/D14 agile decisions', 'D7/D14 敏捷決策')}</span><span class="chip">{_bi('LTV / net-revenue calibration', 'LTV／淨收入校準')}</span><span class="chip">SQL / Python</span></div>
<nav class="links" aria-label="專案連結" data-i18n-aria-en="Project links" data-i18n-aria-zh="專案連結"><a href="{repository_url}">GitHub</a><a href="{repository_url}/blob/main/sql/build_experiment_analysis.sql">{_bi('SQL analysis', 'SQL 分析')}</a></nav></div></header>
<main>
<section id="fast-decision"><div class="wrap"><div class="section-head"><div class="kicker">1 · {_bi('Fast decision', '快速決策')}</div><h2>{_bi('How do you decide within two weeks instead of waiting 30 days?', '如何在兩週內快速決策，而不是等滿 30 天才能確認？')}</h2><p>{_bi('Start with four inputs: conversion uplift, confidence that the lift clears the business threshold, customer-behavior risk, and the recommended action.', '先看四項資訊：轉換率提升、提升超過商業門檻的機率、顧客行為風險，以及對應的建議行動。')}</p></div><div class="indicator-guide"><div class="indicator-item"><strong>{_bi('Conversion uplift', '轉換率提升')}</strong><span>{_bi('Compare treatment with control at D7 and D14.', '比較實驗組與對照組在 D7、D14 的轉換差異。')}</span></div><div class="indicator-item"><strong>{_bi('Decision confidence', '決策信心度')}</strong><span>{_bi(f'Probability that lift exceeds {practical:g} percentage point.', f'轉換率提升超過 {practical:g} 個百分點的機率。')}</span></div><div class="indicator-item"><strong>{_bi('Customer-behavior risk', '顧客行為風險')}</strong><span>{_bi('Check customer quality, discount sensitivity, and purchase timing.', '檢查顧客品質、折扣敏感度與購買時點。')}</span></div><div class="indicator-item"><strong>{_bi('Recommended action', '建議行動')}</strong><span>{_bi('Proceed, keep collecting, stop, or limit the rollout.', '決定推進、持續收集、停止，或限制推廣範圍。')}</span></div></div><div class="fast-grid">{''.join(fast_decision_cards)}</div><p class="note"><strong>{_bi(EARLY_DISCLAIMER + '.', 'D14 的顧客行為指標只用來提醒風險，不代表長期結果。')}</strong> {_bi('The purchase-timing comparison is among purchasers and is descriptive, not a causal treatment effect or an individual label.', '購買時點比較僅限已購買者，屬描述性分析，不是因果效果或個人標籤。')}</p></div></section>
<section id="system"><div class="wrap"><div class="section-head"><div class="kicker">2 · {_bi('Dual-track experiment system', '雙軌實驗機制')}</div><h2>{_bi('Fast-track decisions, long-track calibration.', '快軌決策，長軌校準')}</h2><p>{_bi('The fast track uses D7 and D14 conversion and customer-behavior indicators to decide whether to start the next test. The long track continues measuring D30–D180 net revenue per assigned user, then feeds that evidence into later strategy.', '快軌使用 D7／D14 的轉換率與顧客行為指標，判斷是否啟動下一輪測試；長軌持續追蹤 D30–D180 人均淨收入，再將證據回饋後續策略。')}</p></div><div class="decision-map" aria-label="快軌決策與長軌校準流程" data-i18n-aria-en="Fast-track decision and long-track calibration flow" data-i18n-aria-zh="快軌決策與長軌校準流程"><div class="map-heading"><span>01</span><div><small>END-TO-END EXPERIMENT DECISION SYSTEM</small><h3>{_bi('From randomized cohort to business decision', '從隨機分組到商業決策')}</h3></div></div><div class="decision-flow"><article class="flow-input"><small>{_bi('INPUT', '輸入')}</small><strong>{_bi('Randomized cohort', '隨機實驗群組')}</strong><span>{_bi('D0 assignment and exposure', 'D0 分組與曝光')}</span></article><i class="map-arrow" aria-hidden="true">→</i><div class="flow-zone"><small>{_bi('FAST TRACK · D7–D14', '快軌 · D7–D14')}</small><div class="flow-steps"><article class="map-node"><strong>{_bi('D7 conversion', 'D7 轉換率')}</strong><span>{_bi('Treatment vs control uplift', '實驗組與對照組差異')}</span></article><i class="map-arrow" aria-hidden="true">→</i><article class="map-node"><strong>{_bi('Bayesian evidence', '貝葉斯證據')}</strong><span>{_bi('Probability above the 1pp threshold', '超過 1 個百分點門檻的機率')}</span></article><i class="map-arrow" aria-hidden="true">→</i><article class="map-node"><strong>{_bi('D14 risk check', 'D14 風險檢查')}</strong><span>{_bi('Quality · discount · timing', '品質 · 折扣 · 時點')}</span></article></div></div><i class="map-arrow" aria-hidden="true">→</i><div class="decision-output"><small>{_bi('HUMAN-OWNED DECISION', '人員負責的決策')}</small><div class="decision-grid"><article class="decision-node accent"><b>{_bi('PROCEED', '推進')}</b><span>{_bi('Launch the next test', '啟動下一輪測試')}</span></article><article class="decision-node"><b>{_bi('LIMIT SCOPE', '限制範圍')}</b><span>{_bi('Keep rollout narrow', '維持小範圍')}</span></article><article class="decision-node"><b>{_bi('KEEP COLLECTING', '持續收集')}</b><span>{_bi('Evidence is unresolved', '證據仍不明確')}</span></article><article class="decision-node"><b>{_bi('STOP', '停止')}</b><span>{_bi('Low expected value', '預期價值偏低')}</span></article></div></div></div><div class="long-track"><small>{_bi('LONG TRACK · ECONOMICS', '長軌 · 經濟效益')}</small><span>D30</span><span>D60</span><span>D90</span><span>D180</span><span class="policy-output">{_bi('Calibrate future policy', '校準後續策略')}</span></div><p class="map-legend">{_bi('The system computes evidence; people own the offer, targeting, and rollout decision.', '系統負責計算證據；人員負責優惠、目標客群與推廣決策。')}</p></div></div></section>
<section id="iteration"><div class="wrap"><div class="section-head"><div class="kicker">3 · {_bi('Fast iteration in practice', '快速迭代實務')}</div><h2>{_bi('Three experiments launched roughly every two weeks.', '每約兩週啟動一輪新實驗。')}</h2><p>{_bi('EXP-002 launched on Day 15 using only EXP-001 data available through D14. EXP-003 launched on Day 30 using only EXP-002 data available through its D14 checkpoint. Each adjustment used only information known at the time, avoiding hindsight bias.', 'EXP-002 在第 15 天啟動，只採用 EXP-001 截至 D14 的資料；EXP-003 在第 30 天啟動，只採用 EXP-002 截至 D14 的資料。每次調整都只使用當時已知資訊，避免後見之明偏誤。')}</p></div><figure><img src="assets/experiment_iteration.svg" alt="Three overlapping experiments with D14 evidence boundaries and background economics checkpoints."><figcaption>{_bi('The timeline makes the evidence boundary for each new experiment explicit.', '時間軸清楚標示每輪新實驗在決策當下可使用的資訊範圍。')}</figcaption></figure><div class="experiment-grid">{''.join(experiment_cards)}</div></div></section>
<section id="economics"><div class="wrap"><div class="section-head"><div class="kicker">4 · {_bi('Long-term economics validation', '長期經濟效益驗證')}</div><h2>{_bi('High short-term conversion does not equal durable net revenue.', '短期高轉換，不等於長期淨收入成立。')}</h2><p>{_bi('The D180 backtest shows which early patterns translated into sustained net revenue and improves later decisions.', 'D180 回溯驗證用來確認哪些早期表現轉化為持續的人均淨收入，並改善後續決策。')}</p></div><div class="finding"><h3>{_bi('What D180 showed', 'D180 驗證結果')}</h3><p>{_bi('EXP-001 and EXP-002 showed strong short-term conversion, but their D180 net-revenue intervals still included negative values. After narrowing the offer to apparel and grocery, EXP-003 was supported on both conversion and net revenue.', 'EXP-001 與 EXP-002 的短期轉換率雖高，但 D180 人均淨收入的可信區間仍包含負值；EXP-003 將優惠集中在服飾與生鮮後，轉換率與人均淨收入都獲得支持。')}</p><strong>{_bi('Recommendation: selectively expand EXP-003; do not broadly roll out EXP-001 or EXP-002.', '建議：EXP-003 可小規模精準擴展；EXP-001 與 EXP-002 不宜全面推廣。')}</strong></div><div class="durability-grid">{''.join(durability_cards)}</div><h3>{_bi(metrics['chart_titles']['economics'], economics_title_zh)}</h3><figure><img src="assets/chart_02_rolling_economics.svg" alt="Net-revenue calibration for EXP-001, EXP-002, and EXP-003 at D30, D60, D90, and D180, with the below-zero region shaded red."><figcaption>{_bi('All three experiments share one scale; the red region marks net-revenue outcomes below zero.', '三輪實驗使用同一尺度；紅色區域代表人均淨收入低於零。')}</figcaption></figure></div></section>
<section id="categories"><div class="wrap"><div class="section-head"><div class="kicker">5 · {_bi('Category strategy', '品類策略')}</div><h2>{_bi('Use category economics to decide where to expand, redesign, or wait.', '依品類效益決定優先擴展、重新設計或持續觀測。')}</h2><p>{_bi('D14 evidence identifies categories worth testing first; D180 then confirms long-term economics and guides resource allocation.', 'D14 先找出值得優先測試的品類；D180 再確認長期效益，據此安排資源。')}</p></div><figure><img src="assets/chart_03_category_opportunity.svg" alt="Category evidence for next-test selection and later rollout review."><figcaption>{_bi('The chart separates categories ready for selective expansion from those that need redesign or more evidence.', '圖表區分可選擇性擴展、需要重新設計，以及仍需更多證據的品類。')}</figcaption></figure><div class="category-summary">{category_summary}</div></div></section>
<section id="data"><div class="wrap"><div class="section-head"><div class="kicker">{_bi('Data pipeline', '資料流程')}</div><h2>{_bi('From raw events to decision-ready evidence.', '從原始事件資料到可供決策的指標。')}</h2><p>{_bi('Normalized users, events, orders, redemptions, and experiment exposures flow through DuckDB SQL for cohort assignment and metric aggregation, then Python calculates Bayesian results and long-term net revenue per assigned user.', 'Users、Events、Orders、Redemptions 等原始資料先完成標準化，再由 DuckDB／SQL 進行實驗分流與指標彙總，最後透過 Python 計算貝葉斯結果與長期人均淨收入。')}</p></div><div class="decision-map data-map" aria-label="分析資料處理與發布流程" data-i18n-aria-en="Analytical data preparation and publication flow" data-i18n-aria-zh="分析資料處理與發布流程"><div class="map-heading"><span>02</span><div><small>ANALYTICAL DATA FOUNDATION</small><h3>{_bi('Data preparation, validation, and evidence publication', '資料準備、驗證與證據發布')}</h3></div></div><div class="decision-flow data-flow"><article class="flow-input"><small>{_bi('INPUT', '輸入')}</small><strong>{_bi('Scenario config', '情境設定')}</strong><span>{_bi('Seed · policy · experiment registry', '種子 · 決策政策 · 實驗註冊表')}</span></article><i class="map-arrow" aria-hidden="true">→</i><div class="flow-zone"><small>{_bi('DATA PREPARATION', '資料準備')}</small><div class="flow-steps"><article class="map-node"><strong>{_bi('Normalized raw tables', '標準化原始資料表')}</strong><span>Users · Events · Orders · Redemptions</span></article><i class="map-arrow" aria-hidden="true">→</i><article class="map-node"><strong>{_bi('Experiment-aware SQL', '實驗識別 SQL')}</strong><span>{_bi('Cohorts · horizons · metrics', '群組 · 觀察期 · 指標')}</span></article><i class="map-arrow" aria-hidden="true">→</i><article class="map-node"><strong>{_bi('SQL / Python parity', 'SQL / Python 對帳')}</strong><span>{_bi('Deterministic reconciliation', '可重現的一致性驗證')}</span></article></div></div><i class="map-arrow" aria-hidden="true">→</i><div class="decision-output"><small>{_bi('PUBLISHED EVIDENCE PRODUCTS', '發布的證據產品')}</small><div class="decision-grid"><article class="decision-node accent"><b>{_bi('BAYESIAN SNAPSHOTS', '貝葉斯快照')}</b><span>D7 · D14 · D21 · D30</span></article><article class="decision-node"><b>{_bi('ROLLING ECONOMICS', '滾動經濟效益')}</b><span>D30 · D60 · D90 · D180</span></article><article class="decision-node"><b>{_bi('LEARNING LEDGER', '學習紀錄')}</b><span>{_bi('Known-at-launch evidence', '啟動當下可用證據')}</span></article><article class="decision-node"><b>{_bi('STAKEHOLDER EVIDENCE', '決策者證據')}</b><span>{_bi('Decision-ready outputs', '可供決策的輸出')}</span></article></div></div></div><p class="map-legend">{_bi('Publication happens only after normalized SQL and Python results reconcile.', '標準化 SQL 與 Python 結果完成對帳後，才發布決策證據。')}</p></div></div></section>
<section id="method"><div class="wrap"><details class="method-details"><summary>{_bi('Methodology & limitations', '方法與限制')}</summary><div class="details-body"><h2>{_bi('Methodology & Framework Assumptions', '技術架構與統計假設 (Methodology & Framework Assumptions)')}</h2><p>{_bi(f'The core decision engine uses a weak Beta(1,1) prior, a {practical:.1f}pp practical-significance threshold, and normalized event-level SQL; reproducible SQL/Python dual-track validation is paired with an independent SRM check for assignment integrity.', f'核心決策引擎採用 Beta(1,1) 弱先驗、{practical:.1f} pp 實用顯著性門檻與正規化事件層級 SQL；搭配可重現的 SQL/Python 雙軌數據驗證，並透過獨立 SRM 檢測確保分流完整性。')}</p><ul>{limitations}</ul></div></details></div></section>
</main><footer><div class="wrap">{_bi('Leon Lai | Bayesian Growth Experiment Framework: synthetic-data PoC validation', 'Leon Lai ｜ 貝葉斯成長實驗框架：基於合成數據之 PoC 概念驗證')}</div></footer><div class="language-announcer" aria-live="polite" aria-atomic="true"></div>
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
