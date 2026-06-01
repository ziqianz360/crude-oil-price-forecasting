#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const pptxgen = require("pptxgenjs");

const ROOT = path.dirname(new URL(import.meta.url).pathname);
const OUT = path.join(ROOT, "final_submission");
const RESULTS = path.join(OUT, "four_model_sentiment_results");
const SUMMARY = JSON.parse(fs.readFileSync(path.join(RESULTS, "four_model_sentiment_results.json"), "utf8"));

const pptx = new pptxgen();
pptx.defineLayout({ name: "CUSTOM_WIDE", width: 13.333, height: 7.5 });
pptx.layout = "CUSTOM_WIDE";
pptx.author = "Zhuziqian";
pptx.subject = "WTI crude oil direction forecasting";
pptx.title = "WTI Direction Forecasting Final VIP Presentation";
pptx.company = "VIP Project";
pptx.lang = "en-US";
pptx.theme = {
  headFontFace: "Aptos Display",
  bodyFontFace: "Aptos",
  lang: "en-US",
};

// Adapted from beautiful-html-templates / blue-professional.
const C = {
  bg: "FDFAE7",
  primary: "1E2BFA",
  text: "111111",
  muted: "6B6B6B",
  lightText: "9A9A9A",
  accentLight: "ECEEFF",
  accentMedium: "DDE1FF",
  border: "C9CEF8",
  card: "F5F3E4",
  white: "FFFFFF",
  red: "9B1C1C",
  green: "167A3A",
};

function bg(slide) {
  slide.background = { color: C.bg };
}

function addHeader(slide, section, num) {
  slide.addText(section.toUpperCase(), {
    x: 0.55,
    y: 0.35,
    w: 5.2,
    h: 0.22,
    fontFace: "Aptos",
    fontSize: 8,
    bold: true,
    color: C.primary,
    charSpace: 1.1,
    margin: 0,
  });
  slide.addText(`${String(num).padStart(2, "0")} / 05`, {
    x: 11.6,
    y: 0.35,
    w: 1.1,
    h: 0.22,
    fontSize: 8,
    color: C.primary,
    bold: true,
    align: "right",
    margin: 0,
  });
}

function addTitle(slide, section, title, num) {
  bg(slide);
  addHeader(slide, section, num);
  slide.addText(title, {
    x: 0.55,
    y: 0.72,
    w: 8.9,
    h: 0.62,
    fontFace: "Aptos Display",
    fontSize: 24,
    bold: true,
    color: C.text,
    margin: 0,
    fit: "shrink",
  });
  slide.addShape(pptx.ShapeType.line, {
    x: 0.55,
    y: 1.48,
    w: 12.2,
    h: 0,
    line: { color: C.border, width: 1.2 },
  });
}

function addFooter(slide) {
  slide.addShape(pptx.ShapeType.line, {
    x: 0.55,
    y: 7.07,
    w: 1.1,
    h: 0,
    line: { color: C.primary, width: 2.2 },
  });
  slide.addText("WTI direction forecasting · final VIP project", {
    x: 9.0,
    y: 6.98,
    w: 3.2,
    h: 0.22,
    fontSize: 7.5,
    color: C.muted,
    align: "right",
    margin: 0,
  });
}

function addCard(slide, x, y, w, h, fill = C.card) {
  slide.addShape(pptx.ShapeType.roundRect, {
    x,
    y,
    w,
    h,
    rectRadius: 0.04,
    fill: { color: fill },
    line: { color: C.border, width: 0.8 },
  });
}

function addMetric(slide, value, label, x, y, w = 1.35, color = C.primary) {
  slide.addText(value, {
    x,
    y,
    w,
    h: 0.38,
    fontFace: "Aptos Display",
    fontSize: 20,
    bold: true,
    color,
    align: "center",
    margin: 0,
    fit: "shrink",
  });
  slide.addText(label, {
    x,
    y: y + 0.42,
    w,
    h: 0.26,
    fontSize: 7.5,
    color: C.muted,
    align: "center",
    margin: 0,
    fit: "shrink",
  });
}

function addBody(slide, text, x, y, w, h, opts = {}) {
  slide.addText(text, {
    x,
    y,
    w,
    h,
    fontSize: opts.fontSize ?? 11,
    color: opts.color ?? C.text,
    bold: opts.bold ?? false,
    margin: 0,
    fit: "shrink",
    valign: "top",
    breakLine: false,
    paraSpaceAfterPt: opts.paraSpaceAfterPt ?? 5,
  });
}

function addBullets(slide, items, x, y, w, h, fontSize = 10.5) {
  slide.addText(items.map((text) => ({ text, options: { bullet: { type: "bullet" } } })), {
    x,
    y,
    w,
    h,
    fontSize,
    color: C.text,
    margin: 0,
    fit: "shrink",
    breakLine: false,
    paraSpaceAfterPt: 6,
    valign: "top",
  });
}

function addTable(slide, rows, x, y, w, h, widths, fontSize = 7.4) {
  const table = rows.map((row, rowIndex) =>
    row.map((cell) => ({
      text: String(cell),
      options: {
        bold: rowIndex === 0,
        color: C.text,
        fill: rowIndex === 0 ? { color: C.accentMedium } : { color: rowIndex % 2 ? C.bg : C.card },
        fontSize,
        margin: 0.045,
        align: "center",
        valign: "mid",
        fit: "shrink",
      },
    })),
  );
  slide.addTable(table, {
    x,
    y,
    w,
    h,
    colW: widths,
    border: { color: C.border, width: 0.45 },
  });
}

function image(slide, file, x, y, w, h) {
  if (fs.existsSync(file)) {
    slide.addImage({ path: file, x, y, w, h });
  }
}

function delta(model, metric) {
  return SUMMARY.models[model].delta[metric];
}

function f(x, d = 3) {
  return Number(x).toFixed(d);
}

function signed(x, d = 2) {
  const n = Number(x) * 100;
  return `${n >= 0 ? "+" : ""}${n.toFixed(d)} pp`;
}

// Slide 1
{
  const slide = pptx.addSlide();
  addTitle(slide, "Problem and objective", "Forecasting next-day WTI direction", 1);
  addBody(
    slide,
    "The project predicts whether WTI crude oil closes up or down on the next trading day. The goal is not to find a single winning model, but to understand how model choice, alternative data, and trading rules behave under a leakage-aware time-series setup.",
    0.72,
    1.85,
    6.4,
    1.15,
    { fontSize: 12.5 },
  );
  addBullets(
    slide,
    [
      "Four required models: LightGBM, CNN, RNN, and BiLSTM.",
      "Alternative dataset: FinBERT sentiment from oil-related financial news.",
      "Investment strategy: volatility-targeted directional strategy from LightGBM probabilities.",
      "Final lesson: modest statistical signal does not automatically become economic value.",
    ],
    0.95,
    3.18,
    6.1,
    2.2,
    10.8,
  );
  addCard(slide, 7.75, 1.82, 4.6, 3.35, C.accentLight);
  addMetric(slide, "30", "day rolling window", 8.15, 2.35, 1.1);
  addMetric(slide, "4", "model families", 9.65, 2.35, 1.1);
  addMetric(slide, "386", "test samples", 11.05, 2.35, 1.1);
  addMetric(slide, "1", "alternative dataset", 8.9, 3.75, 1.3);
  addMetric(slide, "1", "trading strategy", 10.45, 3.75, 1.3);
  addBody(
    slide,
    "Report stance: careful, evidence-led, and honest about weak-signal forecasting.",
    8.05,
    5.45,
    3.85,
    0.42,
    { fontSize: 10.5, bold: true },
  );
  addFooter(slide);
  slide.addNotes(`Introduce the project as direction forecasting, not price-level forecasting. Emphasize why direction matters for trading and risk management, then preview the two extensions: FinBERT sentiment and the volatility-targeted strategy.`);
}

// Slide 2
{
  const slide = pptx.addSlide();
  addTitle(slide, "Data and leakage controls", "The pipeline is built around information timing", 2);
  const steps = [
    ["Target", "Label is 1 if tomorrow's WTI price is above today's price; only past information enters the feature window."],
    ["Window", "Each sample uses 30 days of price and macro features; the enhanced version adds a sentiment channel."],
    ["Macro lag", "FRED-MD variables are transformed with t-codes, shifted one month, then forward-filled to daily dates."],
    ["Split", "Train, validation, and test remain chronological; scalers are fit on training data only."],
  ];
  steps.forEach((s, i) => {
    const y = 1.78 + i * 1.02;
    slide.addShape(pptx.ShapeType.ellipse, { x: 0.82, y, w: 0.38, h: 0.38, fill: { color: C.primary }, line: { color: C.primary } });
    slide.addText(String(i + 1), { x: 0.82, y: y + 0.07, w: 0.38, h: 0.14, fontSize: 8.5, bold: true, color: C.bg, align: "center", margin: 0 });
    slide.addText(s[0], { x: 1.42, y: y - 0.02, w: 1.3, h: 0.22, fontSize: 11.5, bold: true, color: C.text, margin: 0 });
    addBody(slide, s[1], 2.65, y - 0.02, 4.3, 0.46, { fontSize: 9.4, color: C.muted });
  });
  addCard(slide, 7.55, 1.82, 4.75, 3.45, C.card);
  slide.addText("Sentiment coverage", { x: 7.9, y: 2.1, w: 2.4, h: 0.24, fontSize: 13, bold: true, color: C.text, margin: 0 });
  const cov = SUMMARY.metadata.source_metadata.splits;
  addMetric(slide, `${cov.train.coverage_pct.toFixed(1)}%`, "train", 7.9, 2.7, 1.25);
  addMetric(slide, `${cov.val.coverage_pct.toFixed(1)}%`, "validation", 9.35, 2.7, 1.25);
  addMetric(slide, `${cov.test.coverage_pct.toFixed(1)}%`, "test", 10.8, 2.7, 1.25);
  addBody(
    slide,
    "The news signal is much more complete in the later period, which is a real limitation when interpreting the sentiment experiment.",
    8.0,
    4.35,
    3.8,
    0.52,
    { fontSize: 9.5 },
  );
  addFooter(slide);
  slide.addNotes(`Walk through the pipeline as a leakage-control story: next-day labels, rolling windows, one-month macro lag, chronological splits, and train-only scaling. Then mention that uneven sentiment coverage is one of the important limitations.`);
}

// Slide 3
{
  const slide = pptx.addSlide();
  addTitle(slide, "Four-model comparison", "Sentiment effects are mixed and model-dependent", 3);
  const rows = [
    ["Model", "Base Acc", "Sent Acc", "Delta", "Base AUC", "Sent AUC"],
    ["LightGBM", "0.554", "0.518", signed(delta("LightGBM", "accuracy")), "0.558", "0.539"],
    ["CNN", "0.531", "0.539", signed(delta("CNN", "accuracy")), "0.469", "0.463"],
    ["RNN", "0.539", "0.510", signed(delta("RNN", "accuracy")), "0.510", "0.498"],
    ["BiLSTM", "0.539", "0.544", signed(delta("BiLSTM", "accuracy")), "0.498", "0.480"],
  ];
  addTable(slide, rows, 0.7, 1.85, 5.55, 2.25, [1.25, 0.84, 0.84, 0.82, 0.84, 0.84], 7.6);
  image(slide, path.join(RESULTS, "metric_comparison.png"), 6.65, 1.72, 5.85, 2.65);
  addCard(slide, 0.82, 4.65, 11.45, 1.35, C.accentLight);
  addBody(
    slide,
    "Interpretation",
    1.08,
    4.9,
    1.25,
    0.22,
    { fontSize: 9.5, bold: true, color: C.primary },
  );
  addBody(
    slide,
    "CNN and BiLSTM show tiny accuracy gains from sentiment, while LightGBM and RNN decline. The broader four-model run is therefore more conservative than the earlier LightGBM-only proof of concept.",
    2.25,
    4.82,
    9.2,
    0.42,
    { fontSize: 10.2 },
  );
  addBody(
    slide,
    "This is a useful final-project finding: alternative data can be plausible and still fragile.",
    2.25,
    5.35,
    8.2,
    0.28,
    { fontSize: 10.2, bold: true },
  );
  addFooter(slide);
  slide.addNotes(`This is the main programming-results slide. Explain that the updated code integrated sentiment into all four models. The results are mixed: small gains for CNN and BiLSTM, declines for LightGBM and RNN. Avoid overstating sentiment as a universal improvement.`);
}

// Slide 4
{
  const slide = pptx.addSlide();
  addTitle(slide, "Statistical evidence", "Small deltas do not pass the paired-test bar", 4);
  const rows = [
    ["Model", "Δ Acc", "Δ F1", "Δ AUC", "McNemar p"],
    ["LightGBM", "-3.63 pp", "-0.130", "-0.018", "0.239"],
    ["CNN", "+0.78 pp", "+0.016", "-0.006", "0.664"],
    ["RNN", "-2.85 pp", "-0.106", "-0.012", "0.329"],
    ["BiLSTM", "+0.52 pp", "-0.006", "-0.018", "0.815"],
  ];
  addTable(slide, rows, 0.72, 1.85, 4.8, 2.25, [1.15, 0.85, 0.85, 0.85, 0.9], 7.8);
  image(slide, path.join(RESULTS, "sentiment_delta_metrics.png"), 6.0, 1.72, 6.25, 2.85);
  image(slide, path.join(RESULTS, "predicted_up_rate.png"), 0.8, 4.55, 5.0, 1.95);
  addCard(slide, 6.25, 4.65, 5.75, 1.35, C.card);
  addBody(
    slide,
    "No model has a McNemar p-value below 0.05, so the paired tests do not support a strong claim that FinBERT sentiment changed classification accuracy on the shared test set.",
    6.55,
    4.95,
    5.1,
    0.52,
    { fontSize: 10.3, bold: true },
  );
  addBody(
    slide,
    "Class-balance diagnostics matter: several neural models predict up too often, so recall/F1 can look better than the trading usefulness really is.",
    6.55,
    5.58,
    5.1,
    0.38,
    { fontSize: 9.5, color: C.muted },
  );
  addFooter(slide);
  slide.addNotes(`Use this slide to show discipline. The paired statistical tests do not support a significant sentiment improvement. Also point out the predicted-up-rate plot, because class imbalance explains why some neural metrics can look deceptively strong.`);
}

// Slide 5
{
  const slide = pptx.addSlide();
  addTitle(slide, "Strategy and lessons", "Forecast quality and trading value are different tests", 5);
  addCard(slide, 0.72, 1.82, 3.55, 2.15, C.accentLight);
  addMetric(slide, "-12.12%", "strategy total return", 0.95, 2.22, 1.25, C.red);
  addMetric(slide, "-0.5245", "strategy Sharpe", 2.55, 2.22, 1.25, C.red);
  addMetric(slide, "-21.28%", "max drawdown", 1.72, 3.15, 1.35, C.primary);
  image(slide, path.join(OUT, "assets", "strategy_2.png"), 4.65, 1.72, 7.45, 2.8);
  addBullets(
    slide,
    [
      "Volatility targeting reduced drawdown but did not create positive risk-adjusted performance.",
      "The rule generated 252 long days, 0 short days, and 25 flat days, so it was not a balanced directional strategy.",
      "Next improvements: probability calibration, validation-selected thresholds, and a direct sentiment/confidence filter.",
    ],
    0.9,
    4.65,
    5.3,
    1.35,
    9.6,
  );
  addCard(slide, 6.65, 4.7, 5.15, 1.25, C.card);
  addBody(
    slide,
    "Connection to alternative-data paper",
    6.95,
    4.95,
    3.5,
    0.2,
    { fontSize: 9.2, color: C.primary, bold: true },
  );
  addBody(
    slide,
    "Yu et al. show that timely alternative data can have economic value. This project shows the next hurdle: turning a weak signal into calibrated, tradable positions.",
    6.95,
    5.27,
    4.45,
    0.38,
    { fontSize: 9.4 },
  );
  addFooter(slide);
  slide.addNotes(`Close with the learning journey. The strategy is not successful in Sharpe terms, but it is valuable diagnostically. It shows that prediction metrics are only the first step; a trading strategy also needs calibrated probabilities, balanced signals, threshold selection, and cost control.`);
}

const outFile = path.join(OUT, "final_presentation_5_slides.pptx");
await pptx.writeFile({ fileName: outFile });

const notes = `# Speaker Notes

## Slide 1
Introduce the project as next-day WTI direction prediction. Emphasize the four required models, the FinBERT alternative dataset, and the volatility-targeted strategy.

## Slide 2
Explain the leakage-aware pipeline: next-day labels, 30-day windows, FRED-MD t-code transformations, one-month macro lag, chronological splits, and train-only scaling.

## Slide 3
Present the new programming result: sentiment was integrated into all four models. The effect is mixed and model-dependent, not a universal improvement.

## Slide 4
Discuss statistical evidence. None of the McNemar tests are significant at 5%, and class-balance diagnostics show why some metrics can be misleading.

## Slide 5
Conclude with the trading lesson. Volatility targeting reduced some risk but did not create positive Sharpe; future work should focus on calibration, threshold selection, and stronger alternative data.
`;
fs.writeFileSync(path.join(OUT, "speaker_notes.md"), notes, "utf8");

console.log(`Wrote ${outFile}`);
