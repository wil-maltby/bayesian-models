# Bayesian Predictive Models

The goal of this project was to develop a Bayesian model to predict receiving yards of NFL wide receivers in their next game, given any pre-game data available. The [full paper I wrote can be found here](https://wil-maltby.github.io/project-1.html). The purpose of this repository is to share the code used to produce the results in the paper as well as other bayesian models I explored while performing the analysis. 




# Introduction

The goal of this project is to develop a Bayesian model to predict receiving yards of NFL wide receivers in their next game, given any pre-game data available. I will explore potential predictors and the nature of their relationship to the response variable. The use case assumed is that of betting a receiver will achieve more or less receiving yards than the line set by the sports book. Bayesian methods are well suited to this problem.

When placing bets, the amount wagered must take into account your level of confidence. In any domain where magnitude (bet size) is of equal importance to direction (over/under), posterior predictive distributions shine over point estimates. These distributions provide estimates of the amount of probability mass above or below the betting line. Relying on point estimates alone provides no guidance on bet sizing, creating inefficiencies in an overall strategy.

# Exploratory Analysis

<div class="analysis-row">
<img class="analysis-chart" src="assets/target_dist1.png" alt="Histogram of receiving yards per game with a fitted Gamma curve">
<div class="analysis-copy" markdown="1">

Initially, I started with over 20 years of game history for NFL receivers (NFL-Data-Py Project, 2026). I rank receivers by receiving yards over the 2022 to 2024 seasons and filter to only the top 30 over that time period. This helps avoid sporadic play time of lower caliber receivers. It also reduces the size of the dataset significantly, which helped with the higher runtime of Bayesian models.

The first thing I did is reviewed the distribution of the response variable, receiving yards (game). There was one game where a receiver had negative yards. When considering parametric distributions, I think it's appropriate to drop this and focus on distributions bounded below by zero as they better represent the vast majority of games.

As you can see, receiving yards for this cohort clearly skew right, which is to be expected. The two candidates I considered were Gamma and Exponential distributions. Ultimately, Exponential would not be as useful in this setting as receiving yards clearly don't peak at zero. The chart shows how well a manually fit Gamma distribution overlays onto the response variable distribution. It provides a zero bound, peak shifted forward, and right skew.

The majority of the potential model features are n-game averages, all prior to the game being predicted. I start with averages of the last 2, 4, and 6 games and display scatter-plots to see which metrics stand out and at which n-game average. I also have two features that are recorded the night before the game: spread and over/under total. The spread represents the implied point differential between the two teams and over/under total is the expected point total of both teams combined. Both are determined by the sports book. A negative spread for a team implies they are favored to win.

</div>
</div>

<div class="analysis-row">
<img class="analysis-chart" src="assets/feat5.png" alt="Features">
<div class="analysis-copy" markdown="1">

Scatter-plots of every feature against receiving yards are included in the appendix, but we will focus on the few that stand out here. Receptions, targets, and receiving yards are all going to be highly correlated with each other because yards are a function of receptions which are a function of targets. All exhibit a clear positive relationship to future receiving yards, but no single one stands out. The correlation between receiving yards and the feature are slightly higher for all three in the 6-game average (shown below) than the 2 or 4-game average.

Air yards is the distance any thrown ball travels from the line of scrimmage to the receiver. Air yards, yards after catch (YAC), and receiving first downs all seem to tell a similar story to the above three features (correlation, n-game average difference, etc.). Two things stand out. One is that the 6-game average seems to correlate to higher future performance than the other n-game averages. Second, most of the observations that would be considered very high for a 6-game average led to lower receiving yards in the future. This is a clear indicator of mean reversion, and something that a linear model will not be able to pick up.

Target share represents the proportion of their team's targets that are thrown their way. It exhibits similar traits to the earlier mentioned features except the fact that it lacks a mean reverting dynamic. This makes sense though because a team's number one receiver usually stays their number one.

</div>
</div>

<div class="analysis-row">
<img class="analysis-chart" src="assets/feat6.png" alt="Features">
<div class="analysis-copy" markdown="1">

The final two features that stood out were spread and total (covers, 2026). The negative relationship seen between spread and receiving yards can be explained by whether the team is expected to have success. If they are favored to win, they probably have more success passing the ball and therefore, more receiving yards. There are nuances to this that can change the relationship though. Without getting too off track, I will just mention that a team that's winning by a lot will usually throw the ball less due to time management (incomplete passes stop the clock). A receiver on a team that's a heavy favorite has a capped upside because the team will likely not need to continue passing. This explains why the highest observations are where the spread is closest to zero (expected close games). The total feature corresponds to the over/under total point line set by the sports book. It is straightforward to interpret the relationship. More points expected correlates to more passing success.

</div>
</div>

# Model


I assume the response variable is well represented by Gamma and develop the code for a Gamma generalized linear model. We use a log-link function to keep μ positive (UVA, 2026). All features are standardized before running the model. With n total features and an intercept β₀, we have the following model:

<img class="quarter-width" src="assets/formulas.png" alt="formulas">

I use a weakly informative normal prior for my coefficients. I use a Gamma prior for α with shape of 2 and rate of 1 because its expected value is 2. I'm making sure that α is not near or below one because the mode would become zero for the response distribution.

The mean value of the response Gamma distribution μ is equal to α/β (β being the rate parameter of the response distribution, not a coefficient), so rearranging the values gives β = α/μ. This is how I arrived at the final parameters above for the response distribution.

I run the model and get summary statistics. I include the full table in the appendix but cover select coefficients here. There were no issues with convergence which is shown by the effective sample size (ESS>100) and r̂ values (<1.01). I'm using a 90% HDI because I repeatedly found that all variables would include 0 in their 95% HDI. The less conservative 90% HDI quickly revealed which coefficients had the most impact compared to others. Some of those that did were a bit surprising. 

<img class="full-width" src="assets/table1.png" alt="Model summary table">

The predictor receiving_yards_2 has a coefficient with a negative posterior mean, implying 2-game average receiving yards being higher predicts lower receiving yards in the next game, holding other variables constant. At the same time, the 4-game and 6-game average coefficients have posterior distributions centered above zero. This tells me that the short term extreme performances a player might have for a game or two are not sustained for 4 or 6 games very often, further evidence that there's a strong mean reverting nature to receiving yards.

Spread and total are clearly important predictors, both having 90% HDIs that do not include zero. The relationship they had with receiving yards held from our earlier analysis, negative for spread and positive for over/under point total.

The one feature that was significant but confusing is the 6-game average of receiving fumbles. Fumbles are a bad thing. If a receiver fumbles more than once in 6 games, it may be punished by reduced play time which makes the negative relationship counterintuitive. On the other hand, receivers who are fumbling more are also likely playing more in general. That would lead to the relationship we see here.

The model had an in-sample R² value of 41.4%, so it's explaining just under half of the variation in the response variable training data. In the code, I set up the 2024 season as a test set, only using 2022 and 2023 during training. One issue that came up was handling the different sizes of the dataset. The test set was not of equal size which was causing problems. I solved this by using the coords argument when defining the model to explicitly label the data and give it dimensions (pymc, 2026).

<div class="image-pair">
  <img src="assets/histIS.png" alt="In-sample histogram">
  <img src="assets/histOOS.png" alt="Out-of-sample histogram">
</div>

The posterior predictive distribution is shown above against the distribution of both in-sample and out of sample data. Visually, the model seems to be centered near the actual mean for both. The right skew is handled in both as well. One interesting thing to note is that the peak of the predictive distributions are too narrow compared to the actual observations. The average actual receiving yards was 67 with a standard deviation of 40. The model achieved a mean absolute error OOS of 32. It isn't great but it's a respectable starting point for further work.

<div class="analysis-row">
<img class="analysis-chart" src="assets/JJgraph.png" alt="Justin Jefferson posterior predictive distribution">
<div class="analysis-copy" markdown="1">

I want to review a specific example to make things a bit more concrete. In week 4 of the 2024 season, Justin Jefferson and the Vikings played the Packers in a divisional road game. The betting line I found from an old news article put Jefferson's receiving yard line at 100.5 (BettingPros, 2024). So, betting he would end the game over or under 100.5 receiving yards pays the same amount. I pull the posterior predictive distribution in the OOS results for this game specifically.

Before I explore the specifics of this example, I want to be clear that it is one of many. I chose it at random and it turns out to be a good one, but I am not making any statements about the model's ability to generalize from this example. The purpose here is primarily to show the usefulness of Bayesian techniques in this setting.

For this game, the predicted mean was 75.1 yards and the actual was 85.0 yards. When the line was set at 100.5 yards, the model would have shown that 74.7% of the posterior predictive distribution's mass sat below that line. This would imply that we place a larger bet on the under with a high level of confidence, given that so much of the mass is on one side. With a similar frequentist approach, we may have placed a bet on the under, but we would not have known to increase the bet size.

</div>
</div>

## Conclusion

The Gamma GLM built here seems to be a good starting point for modeling receiving yards. Using data from previous games and sportsbook data, an OOS MAE of 32 was achieved which is okay given the volatile nature of single game receiving yards. 

During model development, I found evidence more than once that some trailing n-game average features had a mean reverting nature to them. If high receiving yards over some n-game average has a positive relationship with receiving yards in the future, but extremely high receiving yards shows the opposite relationship, a linear model will not be able to pick this up. This is especially prevalent with a cohort of elite receivers who are more likely to have outlier games. As a future improvement, I would try incorporating quadratic or cubic terms into the Gamma model to better handle this non-linear dynamic. If that showed evidence of success, I would explore tree-based models as well.

A second thing that came to mind when reviewing the performance of Justin Jefferson is that even elite receivers likely have different baselines. Either developing single player models or including unique intercept values by player in the cohort could help to alleviate this. 

Finally, with more time, I'd go after more data. Football is an incredibly complex sport. With twenty-two players on the field at a time, many playing different positions, some interacting with others all the time, some only some time, the possibilities are endless. I'd include trailing n-game averages of their quarterback's performance, recent injury history to the player and any players whose performance can impact theirs, weather data which can be extremely influential on a receiver catching a ball (wind, rain, etc.), and the specific defense and defender that receiver is matched up against.

## Sources

- [Getting Started with Gamma Regression](https://library.virginia.edu/data/articles/getting-started-with-gamma-regression). UVA Library. Accessed 19 Apr. 2026.
- [Out-of-Sample Predictions](https://www.pymc.io/projects/examples/en/latest/generalized_linear_models/GLM-out-of-sample-predictions.html). PyMC. Accessed 19 Apr. 2026.
- [PyMC Dims Module](https://www.pymc.io/projects/docs/en/latest/learn/core_notebooks/dims_module.html). PyMC Dev Documentation. Accessed 19 Apr. 2026.
- [NFL-Data-Py](https://pypi.org/project/nfl-data-py/). PyPI. Accessed 19 Apr. 2026.
- [Historical NFL Game Odds](https://www.covers.com/sportsoddshistory/nfl-game-odds/). SportsOddsHistory.com, 25 Aug. 2021.
- Servodidio, Dan. [NFL Week 4 Same Game Parlay Odds, Picks & Predictions (2024)](https://www.bettingpros.com/articles/nfl-week-4-same-game-parlay-odds-picks-predictions-2024/). BettingPros, 27 Sept. 2024.

## Links

- [GitHub Repository](#)
- [Appendix](./appendix-1.html)
