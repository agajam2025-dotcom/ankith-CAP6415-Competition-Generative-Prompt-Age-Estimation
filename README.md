# CAP6415 Generative Prompt Age Estimation

I estimated the age specified in the prompt used to generate each portrait. My final Kaggle submission scored **5.12 public RMSE**.

## How I prepared the data

I used 424 labeled portraits from the original competition archive to train my regressors. I used both competition ZIPs to obtain all 96 test portraits, with 48 from each archive. I matched the files by image ID and preserved the sample submission order when I exported my predictions.

## How I represented the images

I extracted general visual features with DINOv2 Small and DINOv2 Base. I used a pretrained ViT age classifier to extract age-specific features and probabilities for nine age bands. I also used SigLIP2 for an additional representation of each portrait.

I used a tighter crop to emphasize the face and horizontally flipped views for some of the encoders. I summarized intermediate patch features using their means and standard deviations to capture how visual features varied across parts of each portrait.

## How I trained and combined my models

I trained a neural network to predict a continuous age and the probabilities of exceeding a series of age thresholds. I also trained support vector regression and kernel ridge regression models using similarities between the image embeddings.

I used held-out folds to check the predictions and selected kernel settings using only the training rows within each fold. I combined the models using **72% neural predictions** and **28% kernel predictions**. Within the kernel component, I used **60% support vector regression** and **40% kernel ridge regression**.

I refit the model on all 424 labeled images. I exported one age per test image to `ankith final submission.csv` and verified the columns, row order, and all 96 predictions.

## How I rerun the notebook

I open `ankith_final_submission_competition_1.ipynb` in Colab, select a T4 GPU, and upload both official competition ZIPs when prompted. I list the Python packages in [requirements.txt](requirements.txt). I keep my scored CSV as the record of the Kaggle result because image resizing and runtime differences can change the predictions in a fresh run.
