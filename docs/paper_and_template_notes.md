# Paper And Template Notes For Next Phase

## PowerPoint style direction

Template reference cloned from:

https://github.com/zarazhangrui/beautiful-html-templates

Chosen style direction: `blue-professional`.

Useful design tokens from `templates/blue-professional/template.json`:

- Background: `#FDFAE7`
- Primary accent: `#1E2BFA`
- Main text: `#111111`
- Muted text: `#6B6B6B`
- Typography in HTML template: Space Grotesk display + Inter body
- Tone: professional, modern, calm, trustworthy, polished

For PowerPoint mode, adapt the template rather than exporting HTML directly:

- Use a warm cream slide background.
- Use cobalt blue for section labels, rules, accent bars, and selected metrics.
- Use black or near-black for main content.
- Keep layouts spacious, with clear top labels and restrained cards.
- Avoid decorative clutter; the style should feel like a clean research/consulting deck.

## Alternative-data paper notes

Primary paper:

Yu, H., Hao, X., Wu, L., Zhao, Y., & Wang, Y. (2023). *Eye in outer space: satellite imageries of container ports can predict world stock returns*. Humanities and Social Sciences Communications, 10, Article 383. https://doi.org/10.1057/s41599-023-01891-9

Local file:

`41599_2023_1891_MOESM1_ESM.docx`

Important details to use in the report:

- The paper uses Sentinel-2 satellite images of global container ports as alternative data.
- The economic intuition is that container activity proxies for real trade and production conditions before slower official macroeconomic data are released.
- The paper emphasizes information timing: Level-1C Sentinel-2 images are available quickly, while higher-level processed imagery can be delayed.
- Their forecasting design avoids future information by training on earlier observations and evaluating later out-of-sample returns.
- Their computer-vision pipeline identifies container areas using semantic segmentation; the reported dataset includes 83,672 daily observations across 212 subregions of 48 major ports from January 1, 2017 to November 1, 2021.
- They evaluate predictive performance with out-of-sample criteria and compare against benchmark forecasts.
- The paper reports that container information produces economically meaningful investment performance in global equity markets, including an annualized return of 16.38% and Sharpe ratio of 1.19.

How to connect it to this WTI project:

- The paper supports the broader motivation for alternative data: timely, high-frequency signals can reveal real economic activity before traditional macro releases.
- Your FinBERT news sentiment plays a similar role conceptually: it attempts to extract timely market information not captured by lagged macro data.
- The limitation is different: satellite data measure physical activity, while news sentiment is noisy textual information and may reflect market narratives rather than direct fundamentals.
- For the investment-strategy section, use the paper as a contrast: their alternative signal had economic value, while your volatility-targeted strategy shows that even a measurable forecasting signal may fail after thresholds, costs, and risk scaling.

Potential reference list entries:

- Yu, H., Hao, X., Wu, L., Zhao, Y., & Wang, Y. (2023). Eye in outer space: satellite imageries of container ports can predict world stock returns. *Humanities and Social Sciences Communications, 10*, 383. https://doi.org/10.1057/s41599-023-01891-9
- Clark, T. E., & West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics, 138*(1), 291-311.
- He, K., Zhang, X., Ren, S., & Sun, J. (2015). Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification. *Proceedings of the IEEE International Conference on Computer Vision*.
