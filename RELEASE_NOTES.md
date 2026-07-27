# CPA Analysis v1.1

This patch includes small fixes and adds the option to analyze the probability density of on- and off-state lengths, as in M. Kuno 2001.

## Fixes

- Fixed the quit button not working in the GUI because of how Matplotlib handled interactive plots.

## New Features

- Added a gray line to the histogram plot showing the sum of all Gaussian components for easier comparison.
- Added a new analysis option that calculates the probability density of segment lengths.

The probability density is calculated as:

$$
probability\_density[i] = \frac{count[i]}{total\_count \cdot width[i]}
$$

For interior points, the width is:

$$
width[i] = \frac{next\_duration - previous\_duration}{2}
$$

## Experimental

- Added a troubleshooting option that calculates the BIC model weight for the best model. Later, this can be used to determine a threshold for uncertain fits.

The selected-model BIC weight is calculated as:

$$
w_{\mathrm{best}} =
\frac{\max_G \exp(0.5 \cdot \mathrm{BIC}_G - s_{\max})}
{\sum_H \exp(0.5 \cdot \mathrm{BIC}_H - s_{\max})}
$$
