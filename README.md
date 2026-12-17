# Airbnb Nightly Price Prediction

A SAS coursework analysis of advertised nightly prices for reviewed Minneapolis–Saint Paul listings.

## Approach

- Clean listing fields, screen unusual prices and transform the target with a natural logarithm.
- Hold out entire hosts to evaluate performance on unseen hosts.
- Compare LASSO, a decision tree and a random forest. Tune the forest using training data and apply a training-derived smearing correction when converting predictions to dollars.
- Repeat host-grouped splits to assess the stability of model rankings.

## Recorded results

On the primary host holdout, LASSO achieved the lowest dollar RMSE at $177.38, compared with a $303.20 baseline. The forest achieved the lowest dollar MAE at $88.85. These measures emphasize different aspects of error.

Results apply to reviewed listings in the study area. Screening rules flag unusual values and cannot establish that they are data-entry errors.

## Run in SAS Studio

1. Obtain a Twin Cities listings snapshot from [Inside Airbnb](https://insideairbnb.com/get-the-data/). The historical snapshot used for the coursework may differ from current downloads.
2. Place it in your SAS server folder as `listings.csv`. Set `input_dir` in `airbnb_pricing.sas` to that folder's absolute server path.
3. Run the program in a SAS environment with GLMSELECT, HPSPLIT, HPFOREST and HP4SCORE available.

The program writes generated code, model files and reports under the input folder. The source data and generated SAS libraries are excluded from this repository.

Data attribution Inside Airbnb, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
