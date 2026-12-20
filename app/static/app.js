/**
 * Enhanced Incident Similarity Engine — Frontend Logic
 * Handles text input, extraction preview, fixed similarity blend, and results rendering.
 */

const API_BASE = '/api/v1';
const DEFAULT_ALPHA = 0.2;

// --- State ---
let dropdownOptions = {};

// --- Init ---
document.addEventListener('DOMContentLoaded', async () => {
    await loadDropdownOptions();
    await loadEngineStats();
    document.getElementById('match-form').addEventListener('submit', handleSubmit);
    document.getElementById('btn-reset').addEventListener('click', resetForm);

});

async function loadEngineStats() {
    try {
        const res = await fetch(`${API_BASE}/stats`);
        if (!res.ok) return;
        const stats = await res.json();
        const cache = stats.cache_status || {};
        const duplicates = stats.duplicate_summary || {};

        document.getElementById('status-records').textContent = Number(stats.total_records || 0).toLocaleString();
        document.getElementById('status-embeddings').textContent = cache.embeddings?.shape
            ? cache.embeddings.shape.join(' × ')
            : 'Ready';
        document.getElementById('status-features').textContent = cache.enriched_features?.exists ? 'Ready' : 'Missing';
        document.getElementById('status-duplicates').textContent = Number(duplicates.duplicate_records || 0).toLocaleString();
    } catch (err) {
        console.error('Failed to load engine stats:', err);
    }
}

// --- Dropdown Options ---
async function loadDropdownOptions() {
    try {
        const res = await fetch(`${API_BASE}/dropdown-options`);
        dropdownOptions = await res.json();
        populateDropdowns();
    } catch (err) {
        console.error('Failed to load dropdowns:', err);
    }
}

function populateDropdowns() {
    const fields = [
        'triggering_mechanism', 'detonator_type', 'explosive_type',
        'explosive_device_type', 'ied_container', 'shrapnel_type',
        'ied_circuit', 'technical_expertise', 'modus_operandi',
        'motivation', 'target', 'intent', 'region',
    ];
    const filterFields = {
        filter_incident_type: 'incident_type',
        filter_region: 'region',
        filter_explosive_device_type: 'explosive_device_type',
        filter_target: 'target',
    };

    for (const field of fields) {
        const select = document.getElementById(field);
        if (!select || !dropdownOptions[field]) continue;

        const placeholder = select.options[0];
        select.innerHTML = '';
        select.appendChild(placeholder);

        for (const val of dropdownOptions[field]) {
            const opt = document.createElement('option');
            opt.value = val;
            opt.textContent = val;
            select.appendChild(opt);
        }
    }

    for (const [selectId, sourceField] of Object.entries(filterFields)) {
        const select = document.getElementById(selectId);
        if (!select || !dropdownOptions[sourceField]) continue;

        const placeholder = select.options[0];
        select.innerHTML = '';
        select.appendChild(placeholder);

        for (const val of dropdownOptions[sourceField]) {
            const opt = document.createElement('option');
            opt.value = val;
            opt.textContent = val;
            select.appendChild(opt);
        }
    }
}

// --- Extract Preview ---
async function handleExtractPreview() {
    const text = document.getElementById('incident_text').value.trim();
    if (!text) {
        alert('Please enter incident text to extract fields from.');
        return;
    }

    try {
        const res = await fetch(`${API_BASE}/extract`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ incident_text: text }),
        });

        if (!res.ok) throw new Error('Extraction failed');

        const data = await res.json();
        renderExtractionPreview(data.extracted_fields, 'extract-grid', 'extract-preview');
    } catch (err) {
        alert('Extraction error: ' + err.message);
    }
}

function renderExtractionPreview(fields, gridId, containerId) {
    const grid = document.getElementById(gridId);
    const container = document.getElementById(containerId);
    grid.innerHTML = '';

    const sorted = Object.entries(fields).sort((a, b) => a[0].localeCompare(b[0]));
    for (const [field, info] of sorted) {
        const item = document.createElement('div');
        item.className = 'extract-item';
        item.innerHTML = `
            <span class="field-name">${formatFeatureName(field)}</span>
            <span class="field-value">${info.value}</span>
            <span class="field-conf">${(info.confidence * 100).toFixed(0)}%</span>
        `;
        grid.appendChild(item);
    }

    container.style.display = sorted.length > 0 ? 'block' : 'none';
}

// --- Form Submission ---
async function handleSubmit(e) {
    e.preventDefault();

    const btn = document.getElementById('btn-submit');
    btn.classList.add('loading');
    btn.disabled = true;

    const overlay = document.getElementById('loading-overlay');
    overlay.classList.add('active');

    try {
        const payload = buildPayload();

        const res = await fetch(`${API_BASE}/match`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });

        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || 'API Error');
        }

        const data = await res.json();
        renderResults(data);

    } catch (err) {
        alert('Error: ' + err.message);
    } finally {
        btn.classList.remove('loading');
        btn.disabled = false;
        overlay.classList.remove('active');
    }
}

function buildPayload() {
    const payload = {};

    // Text
    const text = document.getElementById('incident_text').value.trim();
    if (text) payload.incident_text = text;

    payload.alpha = DEFAULT_ALPHA;

    // Top K
    payload.top_k = parseInt(document.getElementById('top_k').value) || 5;

    // Structured fields (only if set)
    const selectFields = [
        'triggering_mechanism', 'detonator_type', 'explosive_type',
        'explosive_device_type', 'ied_container', 'shrapnel_type',
        'ied_circuit', 'technical_expertise', 'modus_operandi',
        'motivation', 'target', 'intent', 'region',
    ];

    for (const field of selectFields) {
        const el = document.getElementById(field);
        if (el && el.value) payload[field] = el.value;
    }

    // Text inputs
    const textFields = ['state', 'district'];
    for (const field of textFields) {
        const el = document.getElementById(field);
        if (el && el.value.trim()) payload[field] = el.value.trim();
    }

    // Number inputs
    const numFields = ['sf_killed_no', 'sf_injured_no', 'civilian_killed_no', 'civilian_injured_no'];
    for (const field of numFields) {
        const el = document.getElementById(field);
        if (el && el.value !== '') payload[field] = parseInt(el.value) || 0;
    }

    // Hard filters
    const filterFields = [
        'filter_incident_type', 'filter_state', 'filter_district', 'filter_region',
        'filter_explosive_device_type', 'filter_target', 'filter_date_from', 'filter_date_to',
    ];
    for (const field of filterFields) {
        const el = document.getElementById(field);
        if (el && el.value.trim()) payload[field] = el.value.trim();
    }

    return payload;
}

// --- Render Results ---
function renderResults(data) {
    const section = document.getElementById('results-section');
    section.classList.add('visible');
    section.scrollIntoView({ behavior: 'smooth', block: 'start' });

    const pp = data.post_processing;
    const meta = data.metadata;
    const matches = data.matches;

    // Summary bar
    const topScore = matches.length > 0 ? matches[0].combined_score : 0;
    const scoreClass = topScore >= 75 ? 'high' : topScore >= 50 ? 'medium' : 'low';

    document.getElementById('summary-score').textContent = topScore.toFixed(1) + '%';
    document.getElementById('summary-score').className = 'value ' + scoreClass;

    document.getElementById('summary-confidence').textContent = pp.confidence.replace('_', ' ');
    document.getElementById('summary-confidence').className = 'value ' + pp.confidence;

    const na = pp.network_analysis;
    document.getElementById('summary-network').textContent = na.dominant_network;
    document.getElementById('summary-attribution').textContent = na.attribution_strength;
    document.getElementById('summary-attribution').className = 'value ' + na.attribution_strength;

    document.getElementById('summary-records').textContent = meta.total_records_searched.toLocaleString();
    document.getElementById('summary-filtered').textContent = (meta.filtered_records ?? meta.total_records_searched).toLocaleString();
    document.getElementById('summary-alpha').textContent = `${Math.round(meta.alpha * 100)}% G / ${Math.round((1 - meta.alpha) * 100)}% T`;

    // Anomaly
    const anomalyBanner = document.getElementById('anomaly-banner');
    anomalyBanner.style.display = pp.is_anomaly ? 'flex' : 'none';

    // Extracted fields summary
    const extractCard = document.getElementById('extraction-results-card');
    if (pp.extracted_fields && Object.keys(pp.extracted_fields).length > 0) {
        renderExtractionPreview(pp.extracted_fields, 'extraction-results-grid', 'extraction-results-card');
        extractCard.style.display = 'block';
    } else {
        extractCard.style.display = 'none';
    }

    // Network chart
    renderNetworkChart(na.network_distribution, matches.length);

    // Match cards
    const container = document.getElementById('matches-container');
    container.innerHTML = '';
    for (const match of matches) {
        container.appendChild(createMatchCard(match));
    }
}

function renderNetworkChart(distribution, total) {
    const chart = document.getElementById('network-chart');
    chart.innerHTML = '';

    const sorted = Object.entries(distribution).sort((a, b) => b[1] - a[1]);
    for (const [name, count] of sorted) {
        const pct = (count / total) * 100;
        const row = document.createElement('div');
        row.className = 'network-bar-row';
        row.innerHTML = `
            <span class="network-name">${name}</span>
            <div class="network-bar-track">
                <div class="network-bar-fill" style="width: ${pct}%"></div>
            </div>
            <span class="network-count">${count}</span>
        `;
        chart.appendChild(row);
    }
}

function createMatchCard(match) {
    const card = document.createElement('div');
    card.className = 'match-card';

    const inc = match.incident;
    const combinedClass = match.combined_score >= 75 ? 'high' : match.combined_score >= 50 ? 'medium' : 'low';
    const confidenceText = match.combined_score >= 75 ? 'High' : match.combined_score >= 50 ? 'Medium' : 'Low';

    const details = [
        { label: 'Date', value: inc.date || '—' },
        { label: 'Incident Type', value: inc.incident_type || '—' },
        { label: 'State', value: inc.state || '—' },
        { label: 'District', value: inc.district || '—' },
        { label: 'Region', value: inc.region || '—' },
        { label: 'Place', value: inc.place_of_incident || inc.loc_explosive_device || '—' },
        { label: 'Device', value: inc.explosive_device_type || '—' },
        { label: 'Trigger', value: inc.triggering_mechanism || '—' },
        { label: 'Explosive', value: inc.explosive_type || '—' },
        { label: 'Target', value: inc.target || '—' },
        { label: 'Network', value: inc.terror_network || '—' },
        { label: 'SF Killed', value: inc.sf_killed_no ?? '—' },
        { label: 'SF Injured', value: inc.sf_injured_no ?? '—' },
        { label: 'Civilian Killed', value: inc.civilian_killed_no ?? '—' },
        { label: 'Civilian Injured', value: inc.civilian_injured_no ?? '—' },
    ];

    const detailsHTML = details.map(d => `
        <div class="detail-item">
            <span class="detail-label">${escapeHtml(d.label)}</span>
            <span class="detail-value">${escapeHtml(d.value)}</span>
        </div>
    `).join('');
    const descriptionHTML = escapeHtml(inc.incident_details || '—');

    const contribId = 'contrib-' + match.rank;
    const detailsId = 'details-' + match.rank;
    const contribHTML = renderSimilarityAnalysis(match);

    card.innerHTML = `
        <div class="match-header">
            <div class="match-rank">
                <div class="rank-badge">${match.rank}</div>
                <div>
                    <div class="match-network">${inc.title || 'Incident Record'}</div>
                    <div class="match-location">${inc.terror_network || 'Unknown Network'} • ${inc.place_of_incident || (inc.district ? inc.district + ', ' + inc.state : inc.state || '—')}</div>
                </div>
            </div>
            <div class="match-actions">
                <div class="score-badges">
                    <div class="score-badge">
                        <span class="score-label">Similarity</span>
                        <span class="score-value combined">${match.combined_score.toFixed(1)}%</span>
                    </div>
                    <div class="score-badge">
                        <span class="score-label">Confidence</span>
                        <span class="score-value ${combinedClass}" style="color: var(--${combinedClass === 'high' ? 'success' : combinedClass === 'medium' ? 'warning' : 'danger'});">${confidenceText}</span>
                    </div>
                    <div class="score-badge">
                        <span class="score-label">Gower</span>
                        <span class="score-value gower">${match.gower_similarity.toFixed(1)}%</span>
                    </div>
                    <div class="score-badge">
                        <span class="score-label">Text</span>
                        <span class="score-value text-sim">${match.hybrid_text_similarity.toFixed(1)}%</span>
                    </div>
                </div>
                <button class="toggle-contrib" type="button" onclick="toggleSection('${contribId}', event, 'Similarity Analysis')">Similarity Analysis ▾</button>
                <button class="toggle-contrib" type="button" onclick="toggleSection('${detailsId}', event, 'Details')">Details ▾</button>
            </div>
        </div>
        <div class="contributions-section" id="${contribId}">
            ${contribHTML}
        </div>
        <div class="contributions-section" id="${detailsId}">
            <div class="incident-description">${descriptionHTML}</div>
            <div class="match-details">${detailsHTML}</div>
        </div>
    `;

    return card;
}

function escapeHtml(value) {
    return String(value)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
}

function renderSimilarityAnalysis(match) {
    const explanation = match.explanation || {};
    const breakdown = explanation.score_breakdown || {};
    const keywords = explanation.keyword_overlap || {};
    const duplicateNote = match.duplicate_group_size > 1
        ? `<div class="analysis-note">This record has ${match.duplicate_group_size} exact duplicate description entries in the corpus.</div>`
        : '';

    const scoreRows = [
        ['Final similarity', breakdown.combined],
        ['Gower', breakdown.gower],
        ['Text', breakdown.hybrid_text],
        ['Embedding cosine', breakdown.embedding],
        ['BM25 keyword', breakdown.bm25],
        ['Structured contribution', breakdown.structured_component],
        ['Text contribution', breakdown.text_component],
    ].filter(([, value]) => value !== undefined).map(([label, value]) => `
        <div class="analysis-score">
            <span>${escapeHtml(label)}</span>
            <strong>${Number(value).toFixed(1)}%</strong>
        </div>
    `).join('');

    const renderFieldList = (items, emptyText) => {
        if (!items || items.length === 0) {
            return `<div class="analysis-empty">${escapeHtml(emptyText)}</div>`;
        }
        return items.map(item => `
            <div class="analysis-field">
                <span class="analysis-field-name">${formatFeatureName(item.field)}</span>
                <span class="analysis-field-values">${escapeHtml(item.query_value)} → ${escapeHtml(item.match_value)}</span>
            </div>
        `).join('');
    };

    const keywordTerms = (keywords.overlap_terms || []).map(escapeHtml).join(', ');
    const keywordText = keywordTerms || 'No exact keyword overlap after tokenization';

    return `
        <div class="analysis-grid">
            <div class="analysis-panel">
                <div class="analysis-title">Score Breakdown</div>
                <div class="analysis-score-grid">${scoreRows}</div>
                <div class="analysis-note">Dominant signal: ${escapeHtml(explanation.dominant_signal || '—')}</div>
                ${duplicateNote}
            </div>
            <div class="analysis-panel">
                <div class="analysis-title">Keyword Overlap</div>
                <div class="analysis-keywords">${keywordText}</div>
                <div class="analysis-note">${keywords.overlap_count || 0} of ${keywords.query_token_count || 0} query terms matched lexically.</div>
            </div>
            <div class="analysis-panel">
                <div class="analysis-title">Matched Structured Fields</div>
                ${renderFieldList(explanation.matched_fields, 'No structured fields matched exactly.')}
            </div>
            <div class="analysis-panel">
                <div class="analysis-title">Mismatched Structured Fields</div>
                ${renderFieldList(explanation.mismatched_fields, 'No compared structured fields mismatched.')}
            </div>
            <div class="analysis-panel">
                <div class="analysis-title">Ignored Missing Fields</div>
                ${renderFieldList(explanation.ignored_fields, 'No fields were ignored.')}
            </div>
        </div>
    `;
}

function toggleSection(id, event, defaultText) {
    event.stopPropagation();
    const el = document.getElementById(id);
    el.classList.toggle('open');
    const btn = event.target;
    btn.textContent = el.classList.contains('open') ? defaultText + ' ▴' : defaultText + ' ▾';
}

function formatFeatureName(name) {
    return name.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase())
        .replace('Sf ', 'SF ').replace('Ied ', 'IED ').replace(' No', '');
}

function resetForm() {
    document.getElementById('match-form').reset();
    document.getElementById('results-section').classList.remove('visible');
    document.getElementById('extract-preview').style.display = 'none';
    window.scrollTo({ top: 0, behavior: 'smooth' });
}
