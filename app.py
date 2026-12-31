"""Streamlit screening dashboard.

    streamlit run app.py

Two modes over the same model layer, plus the Colab hand-off out of both:

  * **Campaign screen** — open a panel, see the evidence behind it (tier,
    cross-measured count, leakage checks, provenance), then run molecules down the
    cost funnel: your own uploaded list, or the committed wide library. Ro5/PAINS ->
    binder gate -> per-isoform QSAR -> gap S -> conformal + applicability domain, and
    the picked rows export as a versioned loop contract.
  * **Single molecule** — the same Tier-1+2 scoring for one compound entered as a
    SMILES or by name, reported against the library distribution.

There used to be a third, "Selectivity funnel", which was the JAK campaign with the
campaign's own evidence hidden from it. A screen that does not show what backs it is
the thing this repo exists to argue against, so the funnel became a section inside
the campaign rather than a mode beside it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Draw, rdMolDescriptors

_ASSETS = Path(__file__).parent / "assets"

# Cell tints for the shortlist grid. Streamlit's dataframe parses these colour
# strings itself and cannot resolve CSS custom properties, so the two hues are
# repeated here from assets/tokens.css — keep them in step with the tokens.
_TINT_IN_DOMAIN = "rgba(1, 150, 104, 0.12)"    # --color-safe    #019668
_TINT_UNCERTAIN = "rgba(239, 68, 68, 0.12)"    # --color-danger  #EF4444

st.set_page_config(page_title="chem-predict — selectivity screening",
                   page_icon="🧪", layout="wide", initial_sidebar_state="auto")


# --------------------------------------------------------------------------- #
# Theme
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def _evidence_card(smiles: str, panel_name: str) -> list[str]:
    """The evidence card's lines. Keyed by panel *name*: PanelSpec holds Paths, which
    Streamlit's hasher has no reason to treat as stable cache keys. The assets are
    immutable, so there is no TTL."""
    from src.evidence import evidence_card_lines
    from src.panels import get_panel
    return evidence_card_lines(smiles, get_panel(panel_name))


@st.cache_data(show_spinner=False)
def _verdicts(smiles: str, panel_name: str, nn_sims: dict[str, float]) -> dict:
    """Each isoform cell's grade (L3). Keyed by panel *name* for the same reason
    `_evidence_card` is: a PanelSpec holds Paths, which Streamlit's hasher has no
    reason to treat as stable. `src.verdict` pulls in RDKit through `src.evidence`,
    so the import stays inside the body like every other `src` import here."""
    from src.panels import get_panel
    from src.verdict import grade_isoforms
    return grade_isoforms(smiles, nn_sims, get_panel(panel_name))


@st.cache_data(show_spinner=False)
def _stylesheet() -> str:
    return "\n".join((_ASSETS / name).read_text(encoding="utf-8")
                     for name in ("tokens.css", "app.css"))


def apply_theme() -> None:
    """Inject the token block + component CSS, flagged with Streamlit's active theme.

    `assets/tokens.css` switches its palette on `:root:has(.cp-theme-dark)`, so the
    injected components follow the in-app theme toggle rather than only the OS
    setting. Falls back to the light palette if the theme can't be read.
    """
    try:
        mode = st.context.theme.type
    except Exception:
        mode = "light"
    # st.html() sanitises <style> out of its payload, so the stylesheet goes in
    # through st.markdown(unsafe_allow_html=True); only the theme marker uses st.html.
    st.markdown(f"<style>{_stylesheet()}</style>", unsafe_allow_html=True)
    st.html(f"<span class='cp-theme-{mode}' hidden></span>")


# --------------------------------------------------------------------------- #
# Markup helpers
# --------------------------------------------------------------------------- #
def masthead(tags: list[str]) -> None:
    chips = "".join(f"<span class='cp-tag'>{t}</span>" for t in tags)
    st.html(
        "<header class='cp-masthead'>"
        "<span class='cp-wordmark'>chem<span>·</span>predict</span>"
        "<span class='cp-tagline'>Selectivity-aware screening funnel — CPU-only, "
        "reproducible, uncertainty-aware.</span>"
        f"<span class='cp-masthead-meta'>{chips}</span>"
        "</header>"
    )


def section_head(title: str, deck: str) -> None:
    st.html(f"<div class='cp-sectionhead'><h2>{title}</h2><p>{deck}</p></div>")


def stat_row(stats: list[tuple[str, str, str]], accent_first: bool = False) -> None:
    """Stat cards: (label, value, sub). Values must come from real computation."""
    cards = []
    for i, (label, value, sub) in enumerate(stats):
        cls = " is-accent" if accent_first and i == 0 else ""
        cards.append(
            f"<div class='cp-stat'><span class='cp-stat-label'>{label}</span>"
            f"<span class='cp-stat-value{cls}'>{value}</span>"
            f"<span class='cp-stat-sub'>{sub}</span></div>"
        )
    st.html(f"<div class='cp-stats'>{''.join(cards)}</div>")


def note(html: str) -> None:
    st.html(f"<div class='cp-note'>{html}</div>")


# Measured by `scripts/chirality_audit.py` on the committed JAK assets (STATE.md
# section 3). These are JAK's numbers: the audit has not been run on another panel,
# so the notice says so rather than implying they transfer.
_CHIRALITY_SUNK = "50 JAK1 actives (0.52 %), 31 JAK2 (0.28 %) and 9 JAK3 (0.14 %)"


def _stereo_counts(smiles: list[str]) -> tuple[int, int]:
    """(molecules with any stereocentre, molecules with an unspecified one).

    `CalcNumAtomStereoCenters` counts specified and unspecified centres together, so
    the second number is a subset of the first — the same convention
    `scripts/chirality_audit.py` measures the library with.
    """
    stereo = unspecified = 0
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        if rdMolDescriptors.CalcNumAtomStereoCenters(mol) > 0:
            stereo += 1
        if rdMolDescriptors.CalcNumUnspecifiedAtomStereoCenters(mol) > 0:
            unspecified += 1
    return stereo, unspecified


def interval_disclosure(objects: tuple[str, ...]) -> None:
    """What population each nominal interval was verified on, printed beside it.

    The app advertises a 90 % interval. STATE §18a established that the deployed
    half-width cannot be scored on the sealed fold at all -- 1,358 of that fold's
    3,797 molecules sit inside its own calibration set -- and the figures that do
    exist come from a split with no time separation. Saying which population each
    number belongs to is cheaper than relabelling, and unlike a relabel it is true:
    the clean reconstruction's coverage (STATE §18b) belongs to the harness's own
    interval, not to this one, so those figures stay in README and VALIDATION and
    only the scope is shown here. Keeping them out of this file is what the
    tripwire in tests/test_interval_disclosure.py holds in place.
    """
    from src import conformal          # deferred, as at the bundled_quantiles call

    for obj in objects:
        st.caption(conformal.ISOFORM_CLAIM if obj == "isoform"
                   else conformal.GAP_CLAIM)


def leakage_notice(panel) -> None:
    """Whether this panel's models would be scoring molecules they were trained on.

    Both modes score through the same gate and the same regressors, so both inherit
    the same question. It used to be answered only on the campaign card, which meant
    a chemist scoring one molecule never saw it.

    Two checks, because one does not imply the other: target-level disjointness
    (is a panel member also in the gate's negative basket or the library's target
    list?) and molecule-level overlap (is a library molecule separately assayed on
    this panel?). Only the evidence store can answer the second.
    """
    from src.panels import disjointness_report, library_molecule_overlap

    report = disjointness_report(panel)
    clashes = report["gate_negative_conflicts"] + report["library_conflicts"]
    if clashes:
        st.warning(
            f"**Leakage risk.** {', '.join(clashes)} appears both in this panel and in "
            "the binder gate's negative basket or the screening library, so the gate "
            "would be scoring molecules it was trained on. Results are not trustworthy "
            "until the panel or those sets are changed.")
    else:
        note("<strong>Target-level leakage check passed.</strong> No panel member "
             "appears in the binder gate's negative basket or in the wide library's "
             "target list.")

    overlap = library_molecule_overlap(panel)
    if overlap is None:
        st.warning(
            "**Molecule-level leakage is unchecked on this machine.** Whether any "
            "library molecule is also one of this panel's gate positives needs the "
            "evidence store (`python -m src.data.ingest --library`). Until then, "
            "target-level disjointness is all that has been verified — it does not by "
            "itself make the gate's verdict a prediction rather than recall.")
    elif overlap["gate_positives_in_library"]:
        st.warning(
            f"**{overlap['gate_positives_in_library']} of "
            f"{overlap['library_molecules']} library molecules "
            f"({overlap['fraction']:.2%}) are gate positives for this panel** — the "
            "gate was trained on them, so its verdict on those rows is recall, not "
            "prediction. Small, but it inflates the shortlist toward chemistry the "
            "model has already seen.")
    else:
        note("<strong>Molecule-level leakage check passed.</strong> No library "
             "molecule is a gate positive for this panel, so the gate's verdict on "
             "the library is a genuine prediction.")


def chirality_notice(detail: str = "") -> None:
    """Say, beside the scores themselves, that the representation is stereo-blind.

    This is the first thing a chemist checks, so it sits next to the numbers rather
    than in a footnote: the fingerprint collapses enantiomers, and the applicability
    domain reads the same fingerprint, so neither the score nor the in-domain verdict
    can tell mirror images apart.
    """
    st.warning(
        "**These scores do not distinguish enantiomers (stereoisomers).** Every "
        "prediction here is built on `GetMorganGenerator(radius=2, fpSize=2048)` with "
        "`includeChirality` off, so two mirror images collapse to the same 2048 bits "
        "and get the same score — and the applicability domain, which reads the same "
        "fingerprint, is blind the same way. Measured on the committed JAK training "
        "sets (`scripts/chirality_audit.py`): 1,848 JAK1 molecules (17.7 %) share a "
        f"fingerprint with a stereoisomer, and pooling sinks {_CHIRALITY_SUNK} below "
        "the potency floor, where the screen never passes them on. Those counts are "
        "JAK's — the audit has not been run on another panel."
        + (f"\n\n{detail}" if detail else "")
    )


def idle_prompt(title: str, deck: str) -> None:
    """What a mode shows before the user has asked it to run anything."""
    section_head(title, deck)
    note(f"<strong>Nothing has run yet.</strong> {deck}")


def lead_card(row: pd.Series, target: str, offs: tuple[str, ...]) -> None:
    """Hero card for the best in-domain shortlist survivor.

    "Lead" here is a real rank (highest gap S among in-domain rows in an
    already gap-sorted shortlist), not invented copy — callers only pass a
    row once one exists.
    """
    with st.container(border=True):
        left, right = st.columns([1, 3])
        with left:
            mol = Chem.MolFromSmiles(row["smi"])
            if mol is not None:
                st.image(Draw.MolToImage(mol, size=(220, 180)), width="content")
        with right:
            st.html(
                "<div class='cp-lead-head'>"
                "<span class='cp-chip is-lead'>lead candidate</span>"
                "<span class='cp-chip is-in'>in-domain</span>"
                "</div>"
                f"<p class='cp-lead-smiles'>{row['smi']}</p>"
            )
            stat_row([
                (f"pred {target}", f"{row[f'pred_{target}']:.2f}",
                 f"potency vs {'/'.join(offs)}"),
                ("gap S", f"{row['gap']:+.2f}", "log-units over the worst off-isoform"),
                ("90% CI (scope below)", f"[{row['gap_lo']:+.1f}, {row['gap_hi']:+.1f}]",
                 "split-conformal interval"),
                ("MPO", f"{row['mpo']:.2f}", "geometric mean of desirabilities"),
            ])
            interval_disclosure(("gap",))


def colab_handoff(contract: dict, download_label: str) -> None:
    """Download the contract + open the deep-dive notebook at the pinned commit.

    The two belong together: the Colab link is built from the contract's own
    `code_version`, so the notebook that opens is the commit the contract was
    exported from. The notebook then reads the same `code_version` out of the
    uploaded contract and checks the clone out at it, so `assert_models_match`
    passes by construction rather than by luck.

    Both halves of that pin resolve through GitHub, so an unpushed commit is a
    dead handoff — checked here and said plainly rather than discovered in Colab.
    """
    from src.loop_contract import colab_url, commit_on_remote

    prov = contract["provenance"]
    ref = prov["code_version"]
    url = colab_url(contract)
    col_dl, col_colab = st.columns(2)
    with col_dl:
        st.download_button(download_label, data=json.dumps(contract, indent=2),
                           file_name=f"{contract['case_id']}.json",
                           mime="application/json", type="primary", width="stretch")
    with col_colab:
        if url:
            st.link_button(f"Open the deep dive in Colab @ {ref}", url, width="stretch")
        else:
            st.button("Colab link unavailable", disabled=True, width="stretch",
                      help="Needs a git origin remote and a known commit.")
    if url:
        st.caption(
            f"**1.** Download the contract. **2.** Open the notebook in Colab and "
            f"upload it in the first cell. **3.** The notebook reads `code_version` "
            f"from the contract and checks the clone out at commit `{ref}`, so "
            f"Stage A re-scores through these exact models — and refuses to run if "
            f"it cannot. It hands back an `A_rescore` contract at the end."
        )
        # The download -> upload round trip needs a filesystem, which a phone (or a
        # browser that blocks Colab's upload widget) does not usefully have. The
        # notebook's first cell takes a paste when no file is picked, so the whole
        # handoff can happen between two browser tabs.
        with st.expander("Paste it into Colab instead of downloading"):
            st.caption("Copy this, dismiss the notebook's file picker, and paste it "
                       "at the prompt. Same contract, same pin — no file involved.")
            st.code(json.dumps(contract, separators=(",", ":")), language="json")
        if commit_on_remote(ref) is False:
            st.warning(
                f"Commit `{ref}` is not on the GitHub remote. Colab reads both the "
                f"notebook and the clone from GitHub, not from this machine, so push "
                f"it before opening the deep dive — otherwise the link 404s and the "
                f"pinned checkout fails."
            )
    else:
        st.caption("No Colab link: this checkout has no GitHub origin remote or no "
                   "resolvable commit. The contract still downloads, and the notebook "
                   "runs anywhere the repo is checked out at this contract's commit.")
    provenance(
        [("case id", contract["case_id"]),
         ("molecules", str(len(contract["molecules"]))),
         ("conformal α", f"{prov['conformal_alpha']}"),
         ("code version", prov["code_version"])]
        + [(f"{iso} model", mid) for iso, mid in prov["model_ids"].items()]
    )
    interval_disclosure(("isoform", "gap"))


def provenance(items: list[tuple[str, str]]) -> None:
    body = "".join(
        f"<div class='cp-prov-item'><span class='cp-prov-key'>{k}</span>"
        f"<span class='cp-prov-val'>{v}</span></div>" for k, v in items
    )
    st.html(f"<footer class='cp-provenance'>{body}</footer>")


def mol_grid(df: pd.DataFrame, value_col: str, value_label: str,
             smiles_col: str = "canonical_smiles", id_col: str = "id",
             signed: bool = False, per_row: int = 4):
    """Structure grid with a legend per molecule. `signed` for quantities where the
    direction carries meaning (the selectivity gap), plain otherwise (pChEMBL)."""
    mols, legends = [], []
    for row in df.itertuples():
        mol = Chem.MolFromSmiles(getattr(row, smiles_col))
        if mol is None:
            continue
        mols.append(mol)
        label = getattr(row, id_col) if id_col else f"#{len(mols)}"
        value = getattr(row, value_col)
        legends.append(f"{label}   {value_label} {value:+.2f}" if signed
                       else f"{label}   {value_label} {value:.2f}")
    if not mols:
        return None
    return Draw.MolsToGridImage(mols, molsPerRow=per_row,
                                subImgSize=(240, 200), legends=legends)


# --------------------------------------------------------------------------- #
# Cached compute
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def read_upload(raw: bytes) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(accepted, rejected) rows of an uploaded molecule list — see `src.upload`."""
    from src.upload import parse_list

    return parse_list(raw.decode("utf-8", errors="replace"))


@st.cache_data(show_spinner=False)
def already_measured(panel_name: str, smiles: tuple[str, ...]) -> pd.DataFrame:
    """Uploaded molecules this panel has measured values for (so: recall, not prediction)."""
    from src.panels import get_panel
    from src.upload import measured_overlap

    return measured_overlap(get_panel(panel_name), smiles)


def upload_report(panel_name: str, accepted: pd.DataFrame,
                  rejected: pd.DataFrame) -> tuple[str, ...]:
    """Say what the uploaded file contains before any of it is screened.

    Returns the molecules that will actually be screened. Everything the screen will
    not see — an unreadable line, a duplicate, anything past the cap — is counted and
    shown here, because a list silently shortened is a different experiment from the
    one the user uploaded.
    """
    from src.panels import get_panel
    from src.upload import MAX_UPLOAD

    molecules = tuple(accepted["smi"].head(MAX_UPLOAD))
    stat_row([
        ("Uploaded", f"{len(accepted) + len(rejected)}", "non-empty lines in the file"),
        ("To screen", f"{len(molecules)}", "distinct structures the funnel will see"),
        ("Not screened", f"{len(accepted) + len(rejected) - len(molecules)}",
         "unreadable, duplicate, or past the cap"),
    ], accent_first=True)

    if len(accepted) > MAX_UPLOAD:
        st.warning(
            f"**{len(accepted)} molecules is over the {MAX_UPLOAD} cap**, so the first "
            f"{MAX_UPLOAD} lines of the file are screened and the rest are left out. "
            "That cut is file order — nothing has been scored yet, so there is no "
            "ranking to take a top slice of. Split the file if the tail matters.")

    if not rejected.empty:
        st.warning(f"**{len(rejected)} line(s) will not be screened.** Each one, with "
                   "the reason:")
        st.dataframe(rejected, width="stretch", hide_index=True,
                     column_config={"line": st.column_config.NumberColumn("line", width="small"),
                                    "text": st.column_config.TextColumn("line content", width="large"),
                                    "why": st.column_config.TextColumn("why", width="large")})

    panel = get_panel(panel_name)
    measured = already_measured(panel_name, molecules)
    if measured.empty:
        note(f"<strong>None of these {len(molecules)} molecules has a measured "
             f"{panel.name.upper()} value in this panel's training data</strong>, so "
             "every score below is a prediction rather than a recital.")
    else:
        st.warning(
            f"**{len(measured)} of your {len(molecules)} molecules are already measured "
            f"on this panel** and were part of what these models were fitted on. For "
            f"those, the measured values below are the answer — the screen's score for "
            f"them is recall, not prediction. (Match is exact structure after "
            f"standardisation, so it is a floor: a salt form in the training file "
            f"would not match here.)")
        st.dataframe(measured, width="stretch", hide_index=True,
                     column_config={"smi": st.column_config.TextColumn("SMILES", width="large"),
                                    "gap": st.column_config.NumberColumn(
                                        "measured gap S", format="%+.2f",
                                        help="Measured, not predicted — blank unless "
                                             "every isoform has a value")})
    return molecules


@st.cache_data(show_spinner=False)
def run_funnel(panel_name: str, molecules: tuple[str, ...] | None = None):
    """Screen a library down one panel's selectivity funnel (cached).

    `molecules` is the user's own list when they uploaded one, and None for the
    committed wide library. Either way it is the same `screen_library` call — the
    upload is a different library, not a different pipeline.

    The status container is created *inside* the cached function on purpose: a
    cached function may only drive Streamlit elements it owns, so that its
    replayed output has somewhere to land on a cache hit.

    Each completed screen is recorded as a round in the campaign registry, which is
    what makes a rerun a *second round* rather than an indistinguishable repeat —
    the state Phase 3's active learning will read.
    """
    from src import registry
    from src.funnel import current_model_ids, screen_library
    from src.panels import get_panel

    panel = get_panel(panel_name)
    library = None if molecules is None else pd.DataFrame({"smi": list(molecules)})
    status = st.status("Screening the wide library…" if library is None
                       else f"Screening your {len(library)} molecules…", expanded=True)
    try:
        shortlist = screen_library(panel, library=library, on_step=status.write)
    except Exception:
        status.update(label="Screening failed", state="error")
        raise
    status.update(label="Screen complete", state="complete", expanded=False)

    try:
        registry.append_round(
            campaign_id(panel_name), kind="screen",
            model_ids=current_model_ids(panel), n_molecules=len(shortlist),
            metrics={"in_domain": int(shortlist["in_domain"].sum()) if not shortlist.empty else 0,
                     "best_gap": float(shortlist["gap"].max()) if not shortlist.empty else None},
            scores=shortlist)
    except OSError:
        # A read-only deployment must still be able to screen; losing the audit
        # trail is worse than nothing but far better than losing the result.
        pass
    return shortlist


def campaign_id(panel_name: str) -> str:
    return f"{panel_name}-default"


@st.cache_resource(show_spinner=False)
def get_campaign(panel_name: str):
    """The campaign for a panel — built and persisted on first use.

    `cache_resource` rather than `cache_data`: a Campaign is a live object with a
    PanelSpec behind it, not a picklable frame.
    """
    from src import campaign as camp
    from src.panels import get_panel

    built = camp.build(get_panel(panel_name), campaign_id=campaign_id(panel_name))
    try:
        camp.save(built)
    except OSError:
        pass
    return built


_TIER_CHIP = {"validated": ("is-in", "validated"),
              "bootstrap": ("is-lead", "bootstrap"),
              "insufficient_data": ("is-out", "insufficient data")}


def tier_badge(campaign) -> None:
    """Show a campaign's validation tier and, always, why it has that tier.

    A badge with no reason beside it is just a different flavour of the unearned
    confidence the funnel replaced, so the sentence is not optional.
    """
    css, label = _TIER_CHIP.get(campaign.validation.tier, ("is-out", campaign.validation.tier))
    st.html(f"<div class='cp-tier'><span class='cp-chip {css}'>{label}</span>"
            f"<span class='cp-tier-why'>{campaign.validation.reason}</span></div>")


@st.cache_data(show_spinner=False)
def score_one(smiles: str):
    """Tier-1+2 score for one molecule, its gap percentile, and the reference size.

    The percentile is taken against the molecules that clear the binder gate — the
    population the funnel actually ranks — so the reference count is returned too:
    on the current Tox21 library that set is small, which makes the percentile
    coarse, and a headline number has to carry its own resolution.
    """
    from src.funnel import gap_percentile, library_gap_distribution, score_molecules

    scored = score_molecules([smiles])
    if scored.empty:
        return None, None, 0
    n_ref = len(library_gap_distribution())
    return scored.iloc[0], gap_percentile(float(scored.iloc[0]["gap"])), n_ref


@st.cache_data(show_spinner=False)
def resolve_input(text: str) -> tuple[str, str]:
    """Turn what the user typed into (standardised SMILES, provenance label).

    SMILES first, then a PubChem name lookup — so a valid structure never costs a
    network round trip, and a name still works. Both paths return the neutral
    parent: PubChem serves marketed drugs as salts, and the counterion would move
    the molecule out of the applicability domain it actually belongs in.
    """
    from src.data.pubchem_client import resolve_name
    from src.standardize import standardize

    text = text.strip()
    parent = standardize(text)
    if parent is not None:
        return parent, "parsed as SMILES"
    smiles, cid, title = resolve_name(text)
    return smiles, f"resolved by name → PubChem CID {cid} ({title})"


def funnel_cache_state() -> tuple[bool, str]:
    """(models + library available without training?, honest one-line cost estimate)."""
    from src.conformal import bundled_quantiles
    from src.data import library
    from src.panels import DEFAULT_PANEL as PANEL

    isoforms = PANEL.isoforms
    models = all(any((d / f"{iso}_reg.pkl").exists()
                     for d in (PANEL.model_cache, PANEL.model_bundled))
                 for iso in isoforms)
    domain = all(any((d / f"{iso}.npz").exists()
                     for d in (PANEL.ad_cache, PANEL.ad_bundled))
                 for iso in isoforms)
    ready = models and any(p.exists() for p in (library.CACHE, library.BUNDLED))
    if ready and domain and bundled_quantiles(PANEL).exists():
        return True, ("Models, library, conformal calibration and the applicability "
                      "reference all ship with the repo. This run screens the library "
                      "end to end — a few seconds.")
    if ready:
        return True, ("Models and library are available; the conformal calibration and "
                      "the applicability reference are built on this run — a minute or two.")
    return False, ("Nothing is cached on this machine: the run downloads the ChEMBL "
                   "activity sets and trains the three isoform regressors from "
                   "scratch. Budget 15–30 minutes on a cold CPU.")


# --------------------------------------------------------------------------- #
# Modes
# --------------------------------------------------------------------------- #
def render_funnel(panel_name: str = "jak") -> None:
    from src.funnel import screen_to_contract
    from src.panels import get_panel
    from src.selectivity import POTENCY_FLOOR

    panel = get_panel(panel_name)
    TARGET, OFFS = panel.target, panel.offs
    campaign = get_campaign(panel_name)

    section_head(
        f"{TARGET} selectivity funnel",
        f"A diverse, target-agnostic library run down the cost funnel — Ro5/PAINS, "
        f"then per-isoform QSAR to the selectivity gap <code>S = {TARGET} − max({', '.join(OFFS)})</code>, "
        f"then conformal intervals and applicability domain on the survivors only — "
        f"to a shortlist that is both selective and in-domain."
    )
    tier_badge(campaign)

    # The default entrance is the user's own molecules; the committed wide library is
    # what they get when they bring nothing. Both go into the same `screen_library`
    # call, so an upload is a different library and not a second code path.
    uploaded = st.file_uploader(
        "Screen your own molecules — one SMILES per line, an optional id after it",
        type=["smi", "txt", "csv", "tsv"], key=f"upload_{panel_name}",
        help="Leave this empty to screen the committed wide library instead.")

    started_key = f"funnel_selection_{panel_name}"
    selection: tuple[str, ...] | str = "library"
    if uploaded is not None:
        accepted, rejected = read_upload(uploaded.getvalue())
        if accepted.empty:
            st.error("No readable structure in that file — nothing to screen.")
            if not rejected.empty:
                st.dataframe(rejected, width="stretch", hide_index=True)
            return
        selection = upload_report(panel_name, accepted, rejected)

    if st.session_state.get(started_key) != selection:
        if selection == "library":
            _, cost_line = funnel_cache_state()
            note(f"<strong>Before you start.</strong> {cost_line}")
            label = "Run the funnel"
        else:
            label = f"Screen these {len(selection)} molecules"
        if st.button(label, type="primary", key=f"start_funnel_{panel_name}"):
            st.session_state[started_key] = selection
            st.rerun()
        return

    try:
        sl = run_funnel(panel_name, None if selection == "library" else selection)
    except Exception as err:                      # surface, don't swallow
        st.error(f"{type(err).__name__}: {err}")
        st.session_state[started_key] = None
        return

    if sl.empty:
        st.warning(f"Nothing to rank: no molecule in "
                   f"{'the library' if selection == 'library' else 'your list'} came "
                   f"through the funnel. The run log above says which stage it ended "
                   f"at — the drug-likeness filter, the binder gate, or the potency "
                   f"floor (predicted {TARGET} pChEMBL ≥ {POTENCY_FLOOR}).")
        return

    n_dom = int(sl["in_domain"].sum())
    stat_row([
        ("Shortlist", f"{len(sl)}", "selective + drug-like survivors"),
        ("In-domain", f"{n_dom}", f"{n_dom / len(sl):.0%} of the shortlist is trustworthy"),
        ("Best gap S", f"{sl['gap'].max():+.2f}", "log-units over the worst off-isoform"),
        ("Potency floor", f"{POTENCY_FLOOR:.1f}", f"minimum predicted {TARGET} pChEMBL"),
    ], accent_first=True)

    n_stereo, n_unspec = _stereo_counts(list(sl["smi"]))
    chirality_notice(
        f"In this shortlist: {n_stereo} of {len(sl)} molecules carry at least one "
        f"stereocentre, {n_unspec} of them an unspecified one — for those rows the "
        f"score belongs to the whole set of stereoisomers, not to the structure drawn."
        if n_stereo else
        f"In this shortlist: none of the {len(sl)} molecules has a stereocentre, so "
        f"the limitation does not bite on these rows.")

    in_domain_rows = sl[sl["in_domain"]]
    if not in_domain_rows.empty:
        lead_card(in_domain_rows.iloc[0], TARGET, OFFS)

    st.html(
        "<div class='cp-legend'><span class='cp-chip is-in'>in-domain</span>"
        "both applicability signals agree — the prediction is interpolation"
        "<span class='cp-chip is-out'>uncertain</span>"
        "at least one isoform model is extrapolating</div>"
    )

    view = pd.DataFrame({
        "SMILES": sl["smi"],
        f"pred {TARGET}": sl[f"pred_{TARGET}"].round(2),
        "gap S": sl["gap"].round(2),
        "gap 90% CI (scope below)": [f"[{lo:+.1f}, {hi:+.1f}]" for lo, hi in zip(sl["gap_lo"], sl["gap_hi"])],
        "binder": sl["binder_prob"].round(2),
        "domain": sl["verdict"].map({"in_domain": "in-domain", "uncertain": "uncertain"}),
        "MPO": sl["mpo"].round(2),
    })
    # Tint the domain cell: it is the call the table exists to support, and a
    # legend alone makes the reader translate every row by hand.
    styled = view.style.map(
        lambda v: f"background-color: {_TINT_IN_DOMAIN if v == 'in-domain' else _TINT_UNCERTAIN}",
        subset=["domain"],
    )
    event = st.dataframe(
        styled, width="stretch", hide_index=True, on_select="rerun",
        selection_mode="multi-row", key=f"funnel_table_{panel_name}",
        column_config={
            "SMILES": st.column_config.TextColumn("SMILES", width="large"),
            f"pred {TARGET}": st.column_config.NumberColumn(
                f"pred {TARGET}", format="%.2f", help=f"Predicted {TARGET} pChEMBL"),
            "gap S": st.column_config.NumberColumn(
                "gap S", format="%+.2f",
                help="Selectivity gap in log-units; +1 ≈ 10× selective"),
            "gap 90% CI (scope below)": st.column_config.TextColumn(
                "gap 90% CI (scope below)", help="Split-conformal interval, calibrated on the "
                                   "measured gap and widened by distance from training"),
            "binder": st.column_config.NumberColumn(
                "binder", format="%.2f",
                help=f"Tier-0.5 binder-gate probability P({TARGET} binder). Every shortlisted "
                     f"molecule cleared the gate; the value is its margin above the cutoff."),
            "domain": st.column_config.TextColumn(
                "domain", help="Tanimoto-distance and descriptor-leverage signals combined"),
            "MPO": st.column_config.NumberColumn(
                "MPO", format="%.2f",
                help="Geometric mean of QED, predicted solubility and (1 − tox alert). "
                     "Near zero means one property is disqualifying — the ranking is "
                     "still on gap S, so read this as a veto, not a tie-breaker."),
        },
    )
    interval_disclosure(("gap",))

    picked = list(event.selection.rows)
    section_head("Export a case",
                 "Select rows above to hand them to the offline deep dive. The contract "
                 "pins the exact models, the conformal level and the code version, so "
                 "Stage&nbsp;A can assert it re-scores through the identical models.")

    if not picked:
        st.info("No rows selected — pick one or more molecules in the table to build a contract.")
    else:
        chosen = sl.iloc[picked].reset_index(drop=True)
        img = mol_grid(chosen, "gap", "gap S", smiles_col="smi", id_col="", signed=True)
        if img is not None:
            st.image(img, width="stretch")
        colab_handoff(screen_to_contract(chosen, panel,
                                        campaign_id=campaign.campaign_id),
                      f"Export contract — {len(picked)} molecule"
                      f"{'s' if len(picked) != 1 else ''}")


def render_single(query: str) -> None:
    from src.data.pubchem_client import NameNotFound
    from src.funnel import screen_to_contract
    from src.panels import DEFAULT_PANEL
    from src.selectivity import OFFS, POTENCY_FLOOR, TARGET
    from src.verdict import EVIDENCE_BESIDE, INSUFFICIENT

    section_head(
        "Score one molecule",
        f"The same Tier-1 and Tier-2 scoring the wide screen runs, on a single "
        f"compound — predicted {TARGET}/{'/'.join(OFFS)} potency, the selectivity gap "
        f"<code>S</code> with its conformal interval, the applicability-domain verdict "
        f"and the property axes."
    )
    if not query:
        st.info("Enter a SMILES string or a compound name in the sidebar "
                "(e.g. `ruxolitinib`, or `CCO`).")
        return

    try:
        smiles, provenance_label = resolve_input(query)
    except NameNotFound as err:
        st.error(str(err))
        return
    except Exception as err:
        st.error(f"Structure lookup failed ({type(err).__name__}: {err}). "
                 "A name lookup needs network access to PubChem; a SMILES string does not.")
        return

    try:
        row, percentile, n_ref = score_one(smiles)
    except Exception as err:
        st.error(f"{type(err).__name__}: {err}")
        return
    if row is None:
        st.error("RDKit could not build a molecule from that structure.")
        return

    # The binder gate reframes everything below it. The regressors emit a pChEMBL
    # for any structure, so a non-binder still gets a gap and a percentile — but the
    # wide screen would drop it before ranking, and saying so up front stops the
    # percentile from reading as endorsement of a molecule the models never saw.
    if "is_binder" in row and not bool(row["is_binder"]):
        st.warning(
            f"**Binder gate: unlikely JAK binder** — P(binder) "
            f"{float(row['binder_prob']):.2f}. This molecule looks unlike the JAK actives "
            f"the models were trained on, so the wide screen would gate it out before Tier 1. "
            f"The gap, percentile and interval below are shown for completeness — read them "
            f"as *what the regressors extrapolate*, not as a selectivity claim."
        )

    # Percentile leads. A lone gap value is weakly supported — the 90 % interval
    # spans ~±2 pchembl and usually crosses zero — while the *ranking* is what was
    # validated (Spearman 0.80 against measured gaps, and 0.33 on the Ki/Kd subset
    # against a 0.66 same-size control, so even the ranking is partly assay
    # conditions). Reporting the rank first keeps the headline on the claim the
    # evidence actually supports.
    gap, lo, hi = float(row["gap"]), float(row["gap_lo"]), float(row["gap_hi"])

    # L3: each isoform cell's grade. The grade governs what this screen prints — an
    # `insufficient` cell has no evidence standing behind its number, or is named in
    # the sealed non-binder set for that isoform, so the number is withheld and the
    # reason takes its place. The regressors still emit the value; it is this screen that declines
    # to quote it.
    nn_sims = {i: float(row[f"nn_sim_{i}"]) for i in (TARGET, *OFFS)}

    def _why_not(cell) -> str:
        """Why an `insufficient` cell shows no number, in the cell's own words.

        The design names two reason codes and no third, so a cell that is
        `insufficient` for a cause they do not cover — a similarity sitting in no
        measured band — says that in plain words rather than inventing a code.
        """
        return cell.reason or "no measured coverage band for this similarity"

    verdicts = _verdicts(smiles, DEFAULT_PANEL.name, nn_sims)
    target_cell = verdicts[TARGET]
    target_pred = ("—" if target_cell.grade == INSUFFICIENT
                   else f"{row[f'pred_{TARGET}']:.2f}")
    target_sub = (
        f"no number: {_why_not(target_cell)}" if target_cell.grade == INSUFFICIENT else
        f"floor {POTENCY_FLOOR:.1f} — {'clears' if row['meets_floor'] else 'below'}. "
        "A coarse screen, not a potency claim: measured on 414 known non-binders "
        "this floor passes 80.7 % of them (and 99.4 % of real actives)")

    stat_row([
        ("Gap percentile", f"{percentile:.1f}",
         f"rank by gap S among the {n_ref} molecules clearing the binder gate"),
        ("Gap S", f"{gap:+.2f}", "log-units over the worst off-isoform"),
        (f"pred {TARGET}", target_pred, target_sub),
        ("Domain", "in-domain" if row["in_domain"] else "uncertain",
         "both applicability signals agree" if row["in_domain"] else "a model is extrapolating"),
    ], accent_first=True)
    # The gap carries no grade (owner decision, L3), but it is a difference between
    # the same per-isoform predictions the matrix below grades — so where that matrix
    # withholds a cell's number, this gap and its percentile were still computed from
    # it. Saying so is the whole of what this screen can honestly do about it here.
    st.caption(
        "The gap and its percentile are computed from all three per-isoform "
        "predictions, including any the matrix below withholds. Where a cell there "
        "shows no number, the gap above still used one."
    )

    mol_in = Chem.MolFromSmiles(smiles)
    n_def = rdMolDescriptors.CalcNumAtomStereoCenters(mol_in) if mol_in else 0
    n_unspec = (rdMolDescriptors.CalcNumUnspecifiedAtomStereoCenters(mol_in)
                if mol_in else 0)
    if n_def and n_unspec:
        detail = (f"**This molecule has {n_def} stereocentre"
                  f"{'s' if n_def != 1 else ''}, {n_unspec} of them unspecified.** "
                  f"The numbers above are one score for every stereoisomer of it.")
    elif n_def:
        detail = (f"**This molecule has {n_def} specified stereocentre"
                  f"{'s' if n_def != 1 else ''}.** Its mirror image scores identically "
                  f"here, so the numbers above cannot separate them.")
    else:
        detail = ("**This molecule has no stereocentre**, so the limitation does not "
                  "bite on this structure.")
    chirality_notice(detail)

    # A single-molecule box invites famous drugs, and every marketed JAK inhibitor
    # is in ChEMBL and therefore in the training set. A Tanimoto nearest neighbour
    # of 1.0 means the model is reciting a molecule it was fitted on, which is a
    # different claim from a prediction and has to be said out loud.
    memorised = [i for i in (TARGET, *OFFS) if float(row[f"nn_sim_{i}"]) >= 0.999]
    if memorised:
        st.info(
            f"**This molecule is in the training set** for {', '.join(memorised)} "
            f"(Tanimoto nearest neighbour 1.000). The numbers below are a *fit*, not a "
            f"forecast — the model has seen this structure and its measured potency. "
            f"Scaffold-split metrics describe performance on chemotypes the model has "
            f"never seen, so they do not apply here. **That includes the grades "
            f"below:** a grade reads the interval coverage measured in the cell's "
            f"similarity band, and those band figures were measured on molecules the "
            f"model had not seen — so a `covered` grade on a memorised cell describes "
            f"the band, not this cell."
        )

    mol = Chem.MolFromSmiles(smiles)
    left, right = st.columns([1, 2])
    with left:
        if mol is not None:
            st.image(Draw.MolToImage(mol, size=(320, 260)), width="content")
        st.caption(provenance_label)
        st.code(smiles, language=None)
    with right:
        st.markdown(f"**Selectivity gap** `{gap:+.2f}`  90% CI `[{lo:+.2f}, {hi:+.2f}]`")
        st.caption(
            f"The interval is calibrated against the *measured* gap and scaled by how "
            f"far this molecule sits from the training set (nearest neighbour "
            f"{float(row[f'nn_sim_{TARGET}']):.2f}), so it widens where the model is "
            f"extrapolating instead of quoting one width everywhere.")
        if lo <= 0.0 <= hi:
            st.warning(
                f"The interval crosses zero, so this molecule cannot be called "
                f"{TARGET}-selective on its own evidence. What the model supports is its "
                f"**rank**: it sits at the {percentile:.1f}th percentile of the {n_ref} "
                f"gate-clearing molecules"
                + (" — a small reference set, so read the percentile as coarse."
                   if n_ref < 100 else ".") +
                " Selectivity ranking was validated separately (Spearman 0.80 vs "
                "measured gaps, 4.5× enrichment) — but on **pooled assay types**. "
                "On ATP-independent Ki/Kd measurements alone it falls to 0.33, "
                "against 0.66 for a same-size control, so part of that ranking is "
                "assay conditions rather than selectivity.")
        else:
            st.success("The interval excludes zero — the predicted direction of "
                       "selectivity is supported at 90 % confidence. That statement "
                       "is built from all three per-isoform predictions, including "
                       "any the matrix below withholds.")
        interval_disclosure(("gap",))

        st.markdown("**Per-isoform prediction — confidence matrix**")
        st.caption("Tanimoto NN shaded by nearest-neighbour similarity to the training "
                    "set — the applicability-domain signal in fingerprint space.")
        # What each grade in the `verdict` column means, so the column is readable
        # without leaving the screen. JAK3's wording is the only form STATE §18f
        # allows: the two comparisons were not run on the same training folds.
        st.caption(
            "**covered** — this isoform clears the model-versus-lookup check, and the "
            "*interval's* measured coverage in this molecule's similarity band clears "
            "the signed floor, so the cell shows its number and its interval.  \n"
            "**evidence_beside** — the number stands, the interval does not: either "
            "the band's measured coverage is below that floor, or the isoform fails "
            "the check. On JAK3 the model does not clearly beat a lookup — not the "
            "same conditions (STATE §18f), so the cell shows its number beside the "
            "measured evidence and no interval.  \n"
            "**insufficient** — nothing stands behind the number here, so it is "
            "withheld, and the line under the matrix names the cell and its reason "
            "code: no usable structure to find training neighbours from, this "
            "molecule *named in the sealed non-binder set* for that isoform, or a "
            "similarity in no measured band. The sealed record is a membership "
            "fact — the molecule is in that set — and the prediction is withheld "
            "rather than checked against it.  \n"
            "**What `covered` does not mean.** The signed floor sits well below the "
            "nominal level this column advertises, so `covered` says the band's "
            "coverage was *measured and cleared that floor* — not that the nominal "
            "level holds in this band. And the grade is a statement about the "
            "interval's coverage, not about the applicability domain: it never reads "
            "`in domain`, so a `covered` cell can sit on a row whose domain signal "
            "says `no`, and neither is contradicting the other (STATE §19)."
        )
        iso_cells = [verdicts[i] for i in (TARGET, *OFFS)]
        iso_df = pd.DataFrame({
            "isoform": [TARGET, *OFFS],
            "verdict": [c.grade for c in iso_cells],
            # Withheld as a string, not as NaN: a blank cell reads as a missing
            # measurement, and what happened here is a refusal to quote one.
            "pred pChEMBL": ["—" if c.grade == INSUFFICIENT else f"{float(row[f'pred_{i}']):.2f}"
                             for i, c in zip((TARGET, *OFFS), iso_cells)],
            "90% CI (scope below)": [f"[{row[f'lo_{i}']:.2f}, {row[f'hi_{i}']:.2f}]"
                                     if c.show_interval else "—"
                                     for i, c in zip((TARGET, *OFFS), iso_cells)],
            "Tanimoto NN": [round(float(row[f"nn_sim_{i}"]), 3) for i in (TARGET, *OFFS)],
            "in domain": ["yes" if row[f"in_domain_{i}"] else "no" for i in (TARGET, *OFFS)],
        })
        # Intensity-mapped green — --color-safe (#019668) at an alpha scaled to the
        # similarity value itself, so the grid reads its own confidence at a glance.
        styled = iso_df.style.map(
            lambda v: f"background-color: rgba(1, 150, 104, {0.08 + 0.35 * min(1.0, max(0.0, v)):.2f})",
            subset=["Tanimoto NN"],
        ).format({"Tanimoto NN": "{:.3f}"})
        st.dataframe(styled, width="stretch", hide_index=True)
        # The reason reads under the matrix rather than as a column in it. As a
        # seventh column inside this two-thirds column the grid clipped it mid-word
        # at a 1500 px viewport and dropped it altogether at 1280 px, with no
        # scrollbar — and `insufficient` is "no number, *and the reason code*", so a
        # reason the layout eats is not a reason given.
        withheld: dict[str, list[str]] = {}
        for cell in iso_cells:
            if cell.grade == INSUFFICIENT:
                withheld.setdefault(_why_not(cell), []).append(cell.isoform)
        for reason, isoforms in withheld.items():
            st.markdown(f"**{', '.join(isoforms)} — no number:** `{reason}`")
        interval_disclosure(("isoform",))

    # The matrix prints `Tanimoto NN 0.42` and stops there: which molecule that 0.42
    # is, what it was measured at, in which assay and in which year are all in the
    # committed assets and none of them reached the screen. The card is full width
    # rather than inside the column above because ten traceability fields per row do
    # not fit two thirds of one.
    # Opened by default for `evidence_beside` alone: that is the grade whose number
    # stands while its interval has gone silent, and putting the measured values in
    # the place the interval used to occupy is E1's whole purpose. An `insufficient`
    # cell has no prediction for the card to support — on a sealed cell the card's
    # measured values read as the evidence behind a withheld number, which they are
    # not — so it stays closed and the reader opens it. The card reports whatever the
    # nearest training molecules were measured at; it is not the grade's evidence.
    with st.expander("What supports this prediction — measured values of the nearest "
                     "training molecules",
                     expanded=any(c.grade == EVIDENCE_BESIDE for c in verdicts.values())):
        st.markdown("\n\n".join(_evidence_card(smiles, DEFAULT_PANEL.name)))

    section_head("Property axes (MPO)",
                 "Selectivity is not the only thing that disqualifies a molecule. These "
                 "are combined as a geometric mean, so one unacceptable property pulls "
                 "the score down rather than being averaged away.")
    stat_row([
        ("MPO", f"{row['mpo']:.2f}" if pd.notna(row["mpo"]) else "—", "geometric mean of desirabilities"),
        ("QED", f"{row['qed']:.2f}" if pd.notna(row["qed"]) else "—", "RDKit drug-likeness"),
        ("logS", f"{row['logS_pred']:.2f}" if pd.notna(row["logS_pred"]) else "—",
         "predicted, ESOL model"),
        ("Tox alert", f"{row['tox_prob']:.2f}" if pd.notna(row["tox_prob"]) else "—",
         "P(any Tox21 hit) — a screening alert, not a safety verdict"),
    ])

    # The same gate and the same regressors as the screen, so the same leakage
    # question — it is not a property of the campaign card it used to live on.
    section_head("What this score was trained against",
                 "Whether the models behind the numbers above would be scoring "
                 "chemistry they were fitted on.")
    leakage_notice(DEFAULT_PANEL)

    section_head("Hand this molecule to the deep dive",
                 "The contract pins the models, the conformal level and the code version; "
                 "the Colab link opens the notebook at that same commit.")
    # The single-molecule view scores through the default (validated JAK) campaign,
    # so its export is tagged with that campaign rather than left unattributed.
    colab_handoff(screen_to_contract(pd.DataFrame([row]),
                                     campaign_id=get_campaign("jak").campaign_id),
                  "Export contract — 1 molecule")


def render_campaign(panel_name: str) -> None:
    """The screening mode: pick a panel, see what backs it, then screen through it.

    This replaces the v1 single-target screen, which ranked molecules by a composite
    score validated against nothing and carried none of the trust layer the funnel
    was built to add (standardisation, the binder gate, applicability domain,
    conformal intervals). Re-framing it as "start a campaign on a panel" keeps the
    thing it was actually for — pointing the tool at chemistry other than JAK — while
    routing it through the validated cascade instead of around it.
    """
    from src import registry

    campaign = get_campaign(panel_name)
    panel = campaign.panel

    section_head(
        "Campaigns",
        "A campaign is a panel, a library and the models screening it, carrying the "
        "evidence that says how far to trust its output. The JAK campaign is the "
        "validated one; anything else is a bootstrap until its gates have been re-run."
    )
    tier_badge(campaign)

    stat_row([
        ("Panel", panel.label or panel.name, f"{panel.target} vs {', '.join(panel.offs)}"),
        ("Cross-measured", f"{campaign.validation.n_cross_measured}",
         "molecules with a measured gap — what calibration is built from"),
        ("Library", campaign.library, "target-agnostic ChEMBL panel, shared by campaigns"),
        ("Conformal", f"{1 - campaign.conformal_alpha:.0%}", "nominal interval coverage"),
    ], accent_first=True)

    interval_disclosure(("isoform", "gap"))
    leakage_notice(panel)

    if not campaign.validation.supports_selectivity_claim:
        st.error(
            "This campaign cannot make a selectivity claim: there is not enough "
            "cross-measured data to calibrate a gap interval. Screening it would "
            "produce a ranking with no honest uncertainty attached, which is exactly "
            "the failure mode the funnel exists to prevent.")
        return

    rounds = registry.rounds(campaign.campaign_id)
    if rounds:
        st.caption(f"Round history — {len(rounds)} recorded for this campaign.")
        st.dataframe(
            pd.DataFrame([{"round": r.index, "kind": r.kind, "when": r.created[:19],
                           "molecules": r.n_molecules, "code": r.code_version}
                          for r in reversed(rounds)]),
            width="stretch", hide_index=True)
    else:
        st.caption("No rounds recorded yet — running the funnel below logs the first.")

    if not campaign.model_ids:
        st.info(
            f"**Models are not built on this machine for {panel.name}.** Its ChEMBL "
            f"datasets ship with the repo, so the evidence above is real, but the "
            f"{len(panel.isoforms)} regressors, the applicability reference and this "
            "panel's own binder gate are trained on first run — several minutes, "
            "then cached. Only the validated JAK panel ships pre-trained.")

    if campaign.data_version == "unrecorded":
        st.caption(
            "Data release: **unrecorded**. The bundled datasets predate the evidence "
            "store, so which ChEMBL release trained these models was never written "
            "down — the campaign pins its code and its models but not its data. "
            "Rebuilding from `src/data/ingest.py` records it.")

    provenance([("campaign", campaign.campaign_id), ("panel", panel.name),
                ("code version", campaign.code_version),
                ("data version", campaign.data_version),
                ("models", ", ".join(sorted(campaign.model_ids.values())) or "not built here")])

    st.divider()
    render_funnel(panel_name)


# --------------------------------------------------------------------------- #
apply_theme()

with st.sidebar:
    st.markdown("### Mode")
    # Two modes, not three. "Selectivity funnel" was a campaign on the JAK panel with
    # the campaign's own evidence — tier, leakage, provenance — hidden from it, so a
    # user could screen without ever seeing what backed the models. The funnel is now
    # the screening section *inside* a campaign; this is one entrance, not two.
    # segmented_control returns None when the active chip is clicked again.
    mode = st.segmented_control("Mode", ["Campaign screen", "Single molecule"],
                                default="Campaign screen",
                                label_visibility="collapsed") or "Campaign screen"
    st.divider()

    # Every mode runs behind an explicit submit. Switching modes used to fire the
    # workflow immediately off the default text — landing on "Single molecule" scored
    # ruxolitinib and "Target screen" ran a full EGFR screen — so simply looking at a
    # tab cost seconds of compute nobody had asked for.
    if mode == "Single molecule":
        st.markdown("### Score a molecule")
        with st.form("single_form"):
            single_query = st.text_input("SMILES or compound name", value="ruxolitinib")
            single_go = st.form_submit_button("Score molecule", type="primary")
        st.caption("A SMILES string is parsed locally. Anything else is looked up by "
                   "name on PubChem and reduced to its neutral parent, so a salt form "
                   "scores as the drug it is.")
    else:
        from src.panels import PANELS

        st.markdown("### Choose a campaign")
        with st.form("campaign_form"):
            panel_choice = st.selectbox(
                "Selectivity panel", sorted(PANELS),
                format_func=lambda n: PANELS[n].label or n)
            campaign_go = st.form_submit_button("Open campaign", type="primary")
        st.caption("A panel is a target plus the off-targets it must be selective "
                   "against — the gap S is undefined without them. JAK is validated; "
                   "other panels build their models on first open and stay bootstrap "
                   "until their gates are re-run.")
        selected = st.session_state.get(f"funnel_selection_{panel_choice}")
        if selected and st.button("Reset run"):
            st.session_state[f"funnel_selection_{panel_choice}"] = None
            run_funnel.clear()
            st.rerun()

masthead(["CPU-only", "campaign registry"] if mode == "Campaign screen"
         else ["CPU-only", "JAK1 / JAK2 / JAK3", "conformal 90% (scope below)"])
interval_disclosure(("isoform",))

if mode == "Single molecule":
    # The submit flag is remembered, so later reruns (a table selection, an export)
    # keep showing the result instead of resetting to the idle state.
    if single_go:
        st.session_state["single_submitted"] = True
        st.session_state["single_query"] = single_query
    if st.session_state.get("single_submitted"):
        render_single(st.session_state.get("single_query", single_query))
    else:
        idle_prompt("Score a molecule",
                    "Enter a SMILES string or a compound name in the sidebar, then press "
                    "<strong>Score molecule</strong>. Scoring one structure takes about "
                    "0.3&nbsp;s; the library percentile it is ranked against is precomputed.")
else:
    if campaign_go:
        st.session_state["campaign_submitted"] = True
        st.session_state["campaign_panel"] = panel_choice
    if st.session_state.get("campaign_submitted"):
        render_campaign(st.session_state.get("campaign_panel", panel_choice))
    else:
        idle_prompt("Campaign screen",
                    "Pick a selectivity panel in the sidebar and press "
                    "<strong>Open campaign</strong>. The campaign card shows what backs "
                    "the panel — cross-measured data, models, leakage check and its "
                    "validation tier — and then screens either your own molecule list "
                    "or the committed wide library through it.")
