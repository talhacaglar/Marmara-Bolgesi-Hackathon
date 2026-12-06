import { CAMERA_PRESETS, PRESET_ORDER } from './viewer.js';
import { formatDuration } from './upload.js';

function formatToolVal(value, unit) {
  const sign = value > 0 ? '+' : '';
  if (unit === 'deg') return `${sign}${value.toFixed(1)}°`;
  if (unit === '%') return `${Math.round(value)}%`;
  return `${sign}${value.toFixed(1)} ${unit}`;
}

export function exportSixViewSheet({
  viewer,
  toolsSpec,
  values,
  baseMetrics,
  curMetrics,
  elapsedS,
  level,
}) {
  const W = 2100;
  const H = 1485;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');

  // Background
  ctx.fillStyle = '#0f1318';
  ctx.fillRect(0, 0, W, H);

  // Header bar
  ctx.fillStyle = '#151a22';
  ctx.fillRect(0, 0, W, 96);
  ctx.strokeStyle = 'rgba(255,255,255,0.1)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, 96);
  ctx.lineTo(W, 96);
  ctx.stroke();

  ctx.fillStyle = '#edf2f7';
  ctx.font = '600 30px "Segoe UI", system-ui, sans-serif';
  ctx.fillText('3D Burun Simülasyonu — 6 Görünümlük Karşılaştırma Paftası', 40, 52);

  const nowStr = new Date().toLocaleString('tr-TR');
  const metaText = `Tarih: ${nowStr}   ·   Süre: ${formatDuration(elapsedS || 0)}   ·   Basamak: ${level || 'L0'}`;
  ctx.fillStyle = '#94a3b8';
  ctx.font = '400 18px "Segoe UI", system-ui, sans-serif';
  ctx.fillText(metaText, 40, 80);

  // 6 View Pairs Grid (3 cols x 2 rows) on the left 1560 px
  const gridLeft = 40;
  const gridTop = 126;
  const cellW = 492;
  const cellH = 620;
  const gapX = 24;
  const gapY = 26;
  const imgSize = 232;

  PRESET_ORDER.forEach((viewId, idx) => {
    const col = idx % 3;
    const row = Math.floor(idx / 3);
    const x = gridLeft + col * (cellW + gapX);
    const y = gridTop + row * (cellH + gapY);

    // Card background
    ctx.fillStyle = '#151a22';
    ctx.fillRect(x, y, cellW, cellH);
    ctx.strokeStyle = 'rgba(255,255,255,0.12)';
    ctx.strokeRect(x + 0.5, y + 0.5, cellW - 1, cellH - 1);

    // View Title
    const preset = CAMERA_PRESETS[viewId];
    ctx.fillStyle = '#edf2f7';
    ctx.font = '600 20px "Segoe UI", system-ui, sans-serif';
    ctx.fillText(preset.label, x + 16, y + 34);

    // Render Before & After vertically stacked or side-by-side inside card
    const subW = imgSize;
    const subH = 268;
    const bx = x + 10;
    const ax = x + 10 + subW + 8;
    const imgY = y + 52;

    // Square renders cropped nicely into portrait boxes
    const renderPx = 384;
    viewer.renderPoseToBuffer(viewId, 'before', renderPx, (glCanvas) => {
      ctx.drawImage(glCanvas, 24, 0, renderPx - 48, renderPx, bx, imgY, subW, subH * 1.9);
    });
    viewer.renderPoseToBuffer(viewId, 'after', renderPx, (glCanvas) => {
      ctx.drawImage(glCanvas, 24, 0, renderPx - 48, renderPx, ax, imgY, subW, subH * 1.9);
    });

    // Subtle divider between Before and After
    ctx.strokeStyle = 'rgba(255,255,255,0.15)';
    ctx.beginPath();
    ctx.moveTo(ax - 4, imgY);
    ctx.lineTo(ax - 4, imgY + subH * 1.9);
    ctx.stroke();

    // Labels at bottom of each render
    const labelY = y + cellH - 22;
    ctx.fillStyle = '#94a3b8';
    ctx.font = '600 16px "Segoe UI", system-ui, sans-serif';
    ctx.fillText('ÖNCESİ', bx + 8, labelY);

    ctx.fillStyle = '#2dd4bf';
    ctx.fillText('SONRASI', ax + 8, labelY);
  });

  // Right Info Panel
  const panelX = 1604;
  const panelY = 126;
  const panelW = W - panelX - 40;
  const panelH = 1266;

  ctx.fillStyle = '#151a22';
  ctx.fillRect(panelX, panelY, panelW, panelH);
  ctx.strokeStyle = 'rgba(255,255,255,0.12)';
  ctx.strokeRect(panelX + 0.5, panelY + 0.5, panelW - 1, panelH - 1);

  let cy = panelY + 40;
  ctx.fillStyle = '#2dd4bf';
  ctx.font = '600 18px "Segoe UI", system-ui, sans-serif';
  ctx.fillText('UYGULANAN DÜZENLEMELER', panelX + 22, cy);
  cy += 32;

  const tools = (toolsSpec && Array.isArray(toolsSpec.tools)) ? toolsSpec.tools : [];
  const modified = tools.filter((t) => Math.abs(Number(values[t.id]) || 0) > 1e-6);

  if (modified.length === 0) {
    ctx.fillStyle = '#94a3b8';
    ctx.font = '400 17px "Segoe UI", system-ui, sans-serif';
    ctx.fillText('Henüz burun değişikliği uygulanmadı.', panelX + 22, cy);
    cy += 34;
  } else {
    for (const t of modified) {
      const val = Number(values[t.id]) || 0;
      ctx.fillStyle = '#edf2f7';
      ctx.font = '400 17px "Segoe UI", system-ui, sans-serif';
      ctx.fillText(t.label, panelX + 22, cy);

      const formatted = formatToolVal(val, t.unit);
      ctx.fillStyle = '#2dd4bf';
      ctx.font = '600 17px Consolas, monospace';
      const tw = ctx.measureText(formatted).width;
      ctx.fillText(formatted, panelX + panelW - 22 - tw, cy);
      cy += 32;
    }
  }

  // Anthropometric Measurements Section
  cy += 24;
  ctx.strokeStyle = 'rgba(255,255,255,0.1)';
  ctx.beginPath();
  ctx.moveTo(panelX + 20, cy);
  ctx.lineTo(panelX + panelW - 20, cy);
  ctx.stroke();
  cy += 36;

  ctx.fillStyle = '#2dd4bf';
  ctx.font = '600 18px "Segoe UI", system-ui, sans-serif';
  ctx.fillText('ANTROPOMETRİK ÖLÇÜMLER', panelX + 22, cy);
  cy += 34;

  const metricRows = [];
  if (baseMetrics && curMetrics) {
    if (baseMetrics.lengthMm != null) {
      metricRows.push([
        'Burun Uzunluğu',
        `${baseMetrics.lengthMm.toFixed(1)} → ${curMetrics.lengthMm.toFixed(1)} mm`,
      ]);
    }
    if (baseMetrics.goodeRatio != null) {
      metricRows.push([
        'Goode Oranı',
        `${baseMetrics.goodeRatio.toFixed(2)} → ${curMetrics.goodeRatio.toFixed(2)}`,
      ]);
    }
    if (baseMetrics.nasofrontalDeg != null) {
      metricRows.push([
        'Nazofrontal Açı',
        `${baseMetrics.nasofrontalDeg.toFixed(1)}° → ${curMetrics.nasofrontalDeg.toFixed(1)}°`,
      ]);
    }
    if (baseMetrics.nasolabialDeg != null) {
      metricRows.push([
        'Nazolabial Açı',
        `${baseMetrics.nasolabialDeg.toFixed(1)}° → ${curMetrics.nasolabialDeg.toFixed(1)}°`,
      ]);
    }
  }

  if (metricRows.length === 0) {
    ctx.fillStyle = '#94a3b8';
    ctx.font = '400 16px "Segoe UI", system-ui, sans-serif';
    ctx.fillText('Ölçüm noktaları yüklenmedi (tools.json).', panelX + 22, cy);
  } else {
    for (const [name, valStr] of metricRows) {
      ctx.fillStyle = '#94a3b8';
      ctx.font = '400 16px "Segoe UI", system-ui, sans-serif';
      ctx.fillText(name, panelX + 22, cy);
      cy += 24;
      ctx.fillStyle = '#edf2f7';
      ctx.font = '600 17px Consolas, monospace';
      ctx.fillText(valStr, panelX + 22, cy);
      cy += 34;
    }
  }

  // Footer Disclaimer
  ctx.fillStyle = '#64748b';
  ctx.font = '400 15px "Segoe UI", system-ui, sans-serif';
  ctx.fillText(
    'Bu çıktı yalnızca 3D görselleştirme ve simülasyon amaçlıdır; tıbbi tanı veya cerrahi sonuç garantisi değildir.',
    40,
    H - 30,
  );

  return new Promise((resolve) => {
    canvas.toBlob((blob) => {
      if (!blob) {
        resolve(false);
        return;
      }
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'burun-simulasyonu-pafta.png';
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      resolve(true);
    }, 'image/png');
  });
}
