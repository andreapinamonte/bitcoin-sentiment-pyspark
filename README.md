# Bitcoin sentiment analysis with PySpark

> **Sintesi in italiano:** analisi del sentiment di circa 100.000 tweet sul Bitcoin con PySpark, confrontato con il prezzo BTC/USD. Il risultato principale è un limite dei dati: il 93% dei tweet cade in due soli giorni, quindi l'archivio non permette di dire se il sentiment anticipa il prezzo. Il notebook lo dichiara e documenta metodo, validazione e limiti.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andreapinamonte/bitcoin-sentiment-pyspark/blob/main/notebooks/bitcoin_sentiment_pyspark.ipynb)

Sentiment of about 100,000 Bitcoin tweets (positive, negative, neutral), its trend over time, the engagement of negative versus positive tweets, and a comparison with the BTC/USD price. Course project, Data Analytics master at ProfessionAI.

## Business question

A fictional company, MarketPulse, wants to know whether the public mood on Twitter can be read as a signal about Bitcoin:

1. What is the sentiment of the tweets, and how does it change day by day?
2. Do negative tweets get more likes and replies than positive ones?
3. Does sentiment move together with the BTC/USD price, and which one comes first?

## Data

| Source | Content | Size |
| --- | --- | --- |
| Tweets | `id`, user, date, text, likes, replies, retweets | 100,001 rows, 99,849 after cleaning |
| BTC-USD | Daily open, high, low, close, volume | 3,930 days, 17 Sep 2014 to 20 Jun 2025 |

The files are downloaded by the notebook from the course sources, so nothing has to be uploaded. They are not stored in this repository.

**The tweets cover almost no time.** The archive spans 2009 to 2019, but 98.3% of the tweets are from 2019, and 93.1% fall on just two days: 10 and 11 May 2019. This shapes every result below.

## Tools

PySpark (Spark SQL, DataFrames, MLlib), Hugging Face Transformers (Twitter-RoBERTa, XLM-T), VADER, pandas, SciPy, statsmodels, Matplotlib. Run on Google Colab with a Tesla T4 GPU.

## Approach

1. **Cleaning.** Types, nulls, duplicated ids (13) and retweets (139) are handled. Tweets from very frequent accounts (20 or more tweets, 29% of the data) and other low-information patterns are flagged, not deleted, and the main results are repeated without them.
2. **Language routing.** English tweets (80,110), tweets in 10 other languages (16,020, mostly Japanese) and tweets left out because no model covers their language (3,719).
3. **Sentiment labels.** There are no human labels for these tweets, so two models trained on tweets labelled by people act as teachers: Twitter-RoBERTa for English and XLM-T for the other languages. Spark MLlib models (TF-IDF and logistic regression) learn from the teachers' labels as a scalable option.
4. **Validation without manual labelling.** Accuracy on public tweets labelled by people, an emoji check, and agreement with an independent second method (VADER for English).
5. **Time, engagement and price.** Daily and hourly aggregation with Spark SQL; Welch, proportion and Mann-Whitney tests with confidence intervals; correlations and lead-lag with a Bonferroni correction.

## Key findings

**Sentiment.** 96,130 tweets classified: 26.2% positive, 11.7% negative and 62.0% neutral (net sentiment +0.145).

**Over time.** Only 7 days have at least 100 tweets. In the dense window (10 May 08:00 to 12 May 11:00 UTC) the hourly net sentiment of the busiest hours stays between +0.09 and +0.20. No real peak or decline in opinion can be identified: the volume swings follow when the tweets were collected.

![Tweets per day by sentiment](images/daily_sentiment.png)
![Tweets per hour by sentiment](images/hourly_sentiment.png)

**Engagement.** Negative tweets get 10.45 likes on average against 9.31 for positive ones (difference +1.14, 95% CI -1.21 to +3.48, p = 0.34) and 1.05 replies against 1.27 (95% CI -0.54 to +0.10, p = 0.18). The medians are 0. The sign of the difference changes between the three views (all tweets, without heavy posters, without screening indicators), so no direction can be claimed.

**Sentiment and price.** 536 days have both a price and tweets, but only 5 valid day-over-day changes have at least 100 tweets, too few for any correlation, so none is computed. In an exploratory run with a lower threshold (43 changes) the same-day correlation is -0.09, and the strongest lead-lag result (r = -0.29, p = 0.14) does not survive the multiple-test correction. The Granger test was not run for lack of consecutive days.

![Net sentiment and BTC price](images/sentiment_vs_btc_price.png)

**How far the labels can be trusted.** On public tweets labelled by people (not about Bitcoin) the English teacher reaches 76% accuracy on three classes; the multilingual teacher between 52% (Hindi) and 77% (German). Agreement with an independent method on positive and negative tweets (Cohen's kappa) is high for English (0.62), medium for Spanish, Portuguese and French, and low for Japanese (0.37). The Spark MLlib models reproduce the teachers' labels on unseen tweets 74.5% of the time (English) and about 73% (other languages).

## Limitations

- **Period.** With two usable days, the question "does sentiment anticipate the price or follow it?" cannot be answered with this archive. The code can be re-run on a longer one.
- **No human check on Bitcoin tweets.** The reliability indicators are automatic and indirect. Sarcasm and slang are hard for any classifier, and the neutral class collects tweets with no opinion and ambiguous ones.
- **Languages.** Turkish, Russian, Thai and Korean tweets are excluded and counted. Japanese is the largest foreign language (10,934 tweets) and its labels are the least reliable.
- **Representativeness.** These are tweets that mention Bitcoin, selected in an undocumented way. Twitter users are not the general public.
- **Engagement.** Likes and replies are snapshots taken at an unknown date, and most tweets have none.
- **Spark.** Cleaning, flags, language routing, MLlib training and the aggregations run in Spark. The neural teachers label the distinct texts on the driver, using the GPU.
- **Hardware.** The saved results come from one run on a Tesla T4. Without a GPU the code can run but is expected to be much slower, and that path was never run to completion.

## How to run

1. Click **Open in Colab** at the top.
2. Choose **Runtime > Change runtime type > T4 GPU**. A GPU is not guaranteed on the free tier.
3. Run all cells. Step 0.4 checks the hardware, memory and libraries first.

The notebook has a summary at the top, a table of its steps, and a "What the data show, and what is only an interpretation" section at the end.

## Repository structure

```text
notebooks/bitcoin_sentiment_pyspark.ipynb   the full analysis, with saved outputs
images/                                     charts used in this README
README.md
```

## Credits

Sentiment models by Cardiff NLP (`twitter-roberta-base-sentiment-latest`, `twitter-xlm-roberta-base-sentiment`); verification model `lxyuan/distilbert-base-multilingual-cased-sentiments-student`; VADER lexicon.

## Author

Andrea Pinamonte - Junior Data Analyst - [GitHub](https://github.com/andreapinamonte) - [Tableau Public](https://public.tableau.com/app/profile/andrea.pinamonte)
