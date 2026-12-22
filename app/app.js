const tabIds = ['overview','dataset','features','models','ensemble','optimization','backtest','stats','holdings','regimes','conclusion'];

document.addEventListener('DOMContentLoaded', async () => {
  setupTabs();
  await loadDashboardData();
});

function setupTabs() {
  const buttons = document.querySelectorAll('.tab-btn');
  buttons.forEach(button => button.addEventListener('click', () => switchTab(button.dataset.tab)));
  document.getElementById('section-prev').addEventListener('click', () => {
    const index = tabIds.indexOf(activeTab());
    if (index > 0) switchTab(tabIds[index - 1]);
  });
  document.getElementById('section-next').addEventListener('click', () => {
    const index = tabIds.indexOf(activeTab());
    if (index < tabIds.length - 1) switchTab(tabIds[index + 1]);
  });
  updateTabNavigation();
}

function activeTab() {
  return document.querySelector('.tab-panel.active')?.id || tabIds[0];
}

function switchTab(tabName) {
  document.querySelectorAll('.tab-btn').forEach(button => button.classList.toggle('active', button.dataset.tab === tabName));
  document.querySelectorAll('.tab-panel').forEach(panel => panel.classList.toggle('active', panel.id === tabName));
  updateTabNavigation();
  document.getElementById(tabName)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function updateTabNavigation() {
  const index = tabIds.indexOf(activeTab());
  document.getElementById('section-prev').disabled = index === 0;
  document.getElementById('section-next').disabled = index === tabIds.length - 1;
}

async function loadDashboardData() {
  try {
    const [
      selectedFeatures,
      xgbMetrics, lgbmMetrics, lstmMetrics, gruMetrics,
      ensembleWeights, ensembleMetrics,
      netMetrics, grossMetrics,
      bootstrap, psoGap, regime,
      weightsAvgStock, weightsAvgSector, turnover
    ] = await Promise.all([
      fetchJSON('reports/selected_features.json'),
      fetchCSV('reports/xgb_metrics.csv'), fetchCSV('reports/lgbm_metrics.csv'),
      fetchCSV('reports/lstm_metrics.csv'), fetchCSV('reports/gru_metrics.csv'),
      fetchCSV('reports/ensemble_weights.csv'), fetchCSV('reports/ensemble_metrics.csv'),
      fetchCSV('reports/portfolio/metrics_net.csv'), fetchCSV('reports/portfolio/metrics_gross.csv'),
      fetchCSV('reports/portfolio/bootstrap_sharpe_diff.csv'),
      fetchCSV('reports/portfolio/pso_vs_slsqp.csv'),
      fetchCSV('reports/portfolio/regime_analysis.csv'),
      fetchCSV('reports/portfolio/weights_avg_by_stock.csv'),
      fetchCSV('reports/portfolio/weights_avg_by_sector.csv'),
      fetchCSV('reports/portfolio/turnover.csv')
    ]);

    renderSelectedFeatures(selectedFeatures);
    renderModels([xgbMetrics, lgbmMetrics, lstmMetrics, gruMetrics]);
    renderEnsemble(ensembleWeights, ensembleMetrics);
    renderBacktest(netMetrics, grossMetrics);
    renderBootstrap(bootstrap);
    renderPSOGap(psoGap);
    renderHoldings(weightsAvgStock, weightsAvgSector, turnover);
    renderRegimes(regime);
    renderConclusion(ensembleMetrics, bootstrap);
  } catch (error) {
    console.error(error);
  }
}

function fetchCSV(url) {
  return new Promise((resolve, reject) => {
    Papa.parse(url, {
      download: true,
      header: true,
      dynamicTyping: true,
      skipEmptyLines: true,
      complete: results => resolve(results.data),
      error: reject
    });
  });
}

async function fetchJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${url}`);
  return response.json();
}

function number(value, digits = 6) {
  return (typeof value === 'number' && Number.isFinite(value)) ? value.toFixed(digits) : 'not available';
}

function percent(value, digits = 2) {
  return (typeof value === 'number' && Number.isFinite(value)) ? `${(value * 100).toFixed(digits)}%` : 'not available';
}

function rowValue(row, name) {
  return row[name] ?? row[`"${name}"`] ?? row[name.replace('_', '-')];
}

function renderSelectedFeatures(json) {
  const features = json?.selected_features;
  const target = document.getElementById('selected-features');
  target.innerHTML = '';
  if (!Array.isArray(features) || features.length === 0) {
    target.innerHTML = '<span>not available</span>';
    return;
  }
  features.forEach(feature => {
    const tag = document.createElement('span');
    tag.textContent = feature;
    target.appendChild(tag);
  });
}

const modelSettings = {
  XGBoost: '4 trees; depth 5; learning rate 0.05',
  LightGBM: '6 trees; depth 5; learning rate 0.01',
  LSTM: 'Window 10; hidden 32; dropout 0.3; 1 epoch',
  GRU: 'Window 10; hidden 32; dropout 0.1; 1 epoch'
};

function renderModels(files) {
  const names = ['XGBoost', 'LightGBM', 'LSTM', 'GRU'];
  const tbody = document.getElementById('model-tbody');
  tbody.innerHTML = '';
  files.forEach((rows, index) => {
    const val = rows.find(row => row.split === 'val');
    const test = rows.find(row => row.split === 'test');
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><strong>${names[index]}</strong></td>
      <td>${modelSettings[names[index]]}</td>
      <td>${val ? number(val.rmse) : 'not available'}</td>
      <td>${test ? number(test.rmse) : 'not available'}</td>
      <td>${test ? number(test.ic_mean) : 'not available'}</td>
      <td>${test ? percent(test.directional_accuracy) : 'not available'}</td>`;
    tbody.appendChild(tr);
  });
}

function renderEnsemble(weights, metrics) {
  const tbody = document.getElementById('ensemble-weight-tbody');
  tbody.innerHTML = '';
  if (!weights.length) {
    tbody.innerHTML = '<tr><td colspan="4">not available</td></tr>';
  } else {
    weights.forEach(row => {
      const tr = document.createElement('tr');
      tr.innerHTML = `<td><strong>${row.component}</strong></td><td>${percent(row.slsqp_weight)}</td><td>${percent(row.bayesian_mean)}</td><td>${percent(row.bayesian_5pct)} to ${percent(row.bayesian_95pct)}</td>`;
      tbody.appendChild(tr);
    });
  }

  const testRow = metrics.find(row => row.split === 'test' && row.model === 'Ensemble (Bayesian)');
  const target = document.getElementById('ensemble-metrics');
  target.innerHTML = testRow ? `
    <div class="metric-card"><div class="metric-label">Test RMSE</div><div class="metric-value">${number(testRow.rmse)}</div><div class="metric-caption">Ensemble prediction error</div></div>
    <div class="metric-card"><div class="metric-label">Test IC</div><div class="metric-value">${number(testRow.ic_mean)}</div><div class="metric-caption">Prediction and return rank correlation</div></div>
    <div class="metric-card"><div class="metric-label">Directional accuracy</div><div class="metric-value">${percent(testRow.directional_accuracy)}</div><div class="metric-caption">Correct return direction rate</div></div>` :
    '<div class="metric-card"><div class="metric-label">Ensemble test metrics</div><div class="metric-value">not available</div></div>';
}

function metricStrategyKey(row) {
  const key = Object.keys(row).find(k => k.trim() === '' || k.includes('strategy'));
  return key ? row[key] : 'not available';
}

function renderBacktest(net, gross) {
  const netByStrategy = new Map(net.map(row => [row[''] || row.strategy, row]));
  const grossByStrategy = new Map(gross.map(row => [row[''] || row.strategy, row]));
  const order = ['SLSQP+Ensemble','PSO+Ensemble','1/N','MinVar','ClassicalMV','SPY'];
  const tbody = document.getElementById('backtest-tbody');
  tbody.innerHTML = '';

  order.forEach(strategy => {
    const n = netByStrategy.get(strategy);
    const g = grossByStrategy.get(strategy);
    const tr = document.createElement('tr');
    if (strategy === 'SLSQP+Ensemble') tr.classList.add('strategy-main');
    tr.innerHTML = `
      <td><strong>${strategy}</strong>${strategy === 'SLSQP+Ensemble' ? ' <span class="badge-significant">Main</span>' : ''}</td>
      <td>${n ? number(n.sharpe, 3) : 'not available'}</td>
      <td>${g ? number(g.sharpe, 3) : 'not available'}</td>
      <td>${n ? percent(n.ann_return) : 'not available'}</td>
      <td>${n ? percent(n.ann_vol) : 'not available'}</td>
      <td>${n ? percent(n.max_drawdown) : 'not available'}</td>
      <td>${n ? number(n.calmar, 3) : 'not available'}</td>
      <td>${n ? percent(n.avg_turnover_per_rebalance) : 'not available'}</td>
      <td>${strategy === 'SPY' ? '10 bps' : (n ? '10 bps' : 'not available')}</td>`;
    tbody.appendChild(tr);
  });

  const slsqp = netByStrategy.get('SLSQP+Ensemble');
  const equal = netByStrategy.get('1/N');
  document.getElementById('slsqp-sharpe').textContent = slsqp ? number(slsqp.sharpe, 3) : 'not available';
  document.getElementById('equal-sharpe').textContent = equal ? number(equal.sharpe, 3) : 'not available';
}

function renderBootstrap(rows) {
  const tbody = document.getElementById('bootstrap-tbody');
  tbody.innerHTML = '';
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="7">not available</td></tr>';
    return;
  }
  rows.forEach(row => {
    const significant = isBootstrapSignificant(row);
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>${row.block_days ?? 'not available'}</td><td>${row.vs ?? 'not available'}</td>
      <td>${number(row.sharpe_diff, 3)}</td><td>${number(row.CI95_low, 3)}</td><td>${number(row.CI95_high, 3)}</td>
      <td>${number(row.p_value, 4)}</td>
      <td>${significant ? '<span class="badge-significant">Yes</span>' : '<span class="badge-not-significant">No</span>'}</td>`;
    tbody.appendChild(tr);
  });
}

function isBootstrapSignificant(row) {
  const low = Number(row.CI95_low);
  const high = Number(row.CI95_high);
  const pValue = Number(row.p_value);
  const ciExcludesZero = Number.isFinite(low) && Number.isFinite(high) && (low > 0 || high < 0);
  return Number.isFinite(pValue) && pValue < 0.05 && ciExcludesZero;
}

function renderConclusion(modelMetrics, bootstrapRows) {
  const benchmarks = ['1/N', 'MinVar', 'ClassicalMV', 'SPY'];
  const loadedBenchmarks = new Set(bootstrapRows.filter(row => benchmarks.includes(row.vs)).map(row => row.vs));
  const significantBenchmarks = new Set(
    bootstrapRows
      .filter(row => benchmarks.includes(row.vs) && isBootstrapSignificant(row))
      .map(row => row.vs)
  );
  const comparisonsTarget = document.getElementById('significant-benchmarks');
  comparisonsTarget.textContent = loadedBenchmarks.size
    ? `${significantBenchmarks.size} of ${loadedBenchmarks.size}`
    : 'not available';

  const testMetrics = modelMetrics.find(row => row.split === 'test' && row.ic_dates != null);
  const testDays = testMetrics ? String(testMetrics.ic_dates) : 'not available';
  document.getElementById('test-days').textContent = testDays;
  document.getElementById('test-days-limit').textContent = testDays;
}

function renderPSOGap(rows) {
  if (!rows.length) {
    document.getElementById('pso-gap-note').textContent = 'PSO within 0.05 bps of SLSQP: not available';
    return;
  }
  const within = rows.filter(row => Math.abs(row.obj_slsqp_bps - row.obj_pso_bps) <= 0.05).length;
  document.getElementById('pso-gap-note').textContent =
    `PSO within 0.05 bps of SLSQP on ${within} of ${rows.length} dates.`;
}

function renderHoldings(stockRows, sectorRows, turnoverRows) {
  const slsqpStock = stockRows.map(row => ({stock: row[''], weight: row.SLSQP})).filter(row => row.weight != null).sort((a,b) => b.weight-a.weight);
  const concentration = document.getElementById('concentration-cards');
  concentration.innerHTML = `
    <div class="metric-card"><div class="metric-label">Top-5 concentration</div><div class="metric-value">${percent(slsqpStock.slice(0,5).reduce((sum,row)=>sum+row.weight,0))}</div><div class="metric-caption">Share allocated to the five largest holdings</div></div>
    <div class="metric-card"><div class="metric-label">Top-10 concentration</div><div class="metric-value">${percent(slsqpStock.slice(0,10).reduce((sum,row)=>sum+row.weight,0))}</div><div class="metric-caption">Share allocated to the ten largest holdings</div></div>`;

  const stockBody = document.getElementById('holdings-stock-tbody');
  stockBody.innerHTML = slsqpStock.map(row => `<tr><td>${row.stock}</td><td>${percent(row.weight)}</td></tr>`).join('');

  const sectorBody = document.getElementById('holdings-sector-tbody');
  sectorBody.innerHTML = sectorRows.map(row => `
    <tr><td><strong>${row['']}</strong></td><td>${percent(row.SLSQP)}</td><td>${percent(row.PSO)}</td><td>${percent(row.MinVar)}</td><td>${percent(row['1/N'])}</td></tr>`).join('');

  if (!turnoverRows.length) {
    document.getElementById('turnover-cards').innerHTML = '<div class="metric-card"><div class="metric-label">Turnover</div><div class="metric-value">not available</div></div>';
  } else {
    const avg = key => turnoverRows.reduce((sum,row) => sum + (Number(row[key]) || 0), 0) / turnoverRows.length;
    document.getElementById('turnover-cards').innerHTML = `
      <div class="metric-card"><div class="metric-label">SLSQP+Ensemble turnover / rebalance</div><div class="metric-value">${percent(avg('SLSQP+Ensemble'))}</div><div class="metric-caption">Average portfolio traded per rebalance</div></div>
      <div class="metric-card"><div class="metric-label">1/N turnover / rebalance</div><div class="metric-value">${percent(avg('1/N'))}</div><div class="metric-caption">Equal-weight comparison</div></div>`;
  }
}

function renderRegimes(rows) {
  const tbody = document.getElementById('regime-tbody');
  tbody.innerHTML = rows.map(row => `
    <tr><td>${row.split}</td><td>${row.regime}</td><td><strong>${row.strategy}</strong></td><td>${row.days ?? 'not available'}</td>
    <td>${percent(row.ann_return)}</td><td>${percent(row.ann_vol)}</td><td>${number(row.sharpe,3)}</td></tr>`).join('');
  if (!tbody.innerHTML) tbody.innerHTML = '<tr><td colspan="7">not available</td></tr>';

  const dayFor = (split, regime) => rows.find(row => row.split === split && row.regime === regime)?.days;
  document.getElementById('regime-days').innerHTML = `
    <div class="metric-card"><div class="metric-label">High volatility days</div><div class="metric-value">${dayFor('vol','high_vol') ?? 'not available'}</div><div class="metric-caption">SPY volatility above expanding median</div></div>
    <div class="metric-card"><div class="metric-label">Low volatility days</div><div class="metric-value">${dayFor('vol','low_vol') ?? 'not available'}</div><div class="metric-caption">SPY volatility below expanding median</div></div>
    <div class="metric-card"><div class="metric-label">Up-market days</div><div class="metric-value">${dayFor('trend','up') ?? 'not available'}</div><div class="metric-caption">Positive SPY 60-day momentum</div></div>
    <div class="metric-card"><div class="metric-label">Down-market days</div><div class="metric-value">${dayFor('trend','down') ?? 'not available'}</div><div class="metric-caption">Non-positive SPY 60-day momentum</div></div>`;
}
