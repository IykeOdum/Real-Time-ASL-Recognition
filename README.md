Real-Time ASL Sign Recognition Using Computer Vision

Team: Iyke Odum, Ethan Frazier, Quinn Bankhead

This project explores recognizing American Sign Language (ASL) signs using computer vision and machine learning. The long-term goal is real-time recognition from a webcam. The project uses MediaPipe landmarks extracted from WLASL video clips to compare feature representations and classification algorithms. A live webcam demo is available for the existing eight-sign expansion model, while additional offline experiments investigate improvements in recognition accuracy.
Project status
- Three-sign baseline: Static hand landmarks and K-nearest neighbors (KNN).
- Eight-sign dataset expansion: Additional signs, classifier comparisons, and a webcam demonstration.
- Recognition accuracy enhancement: Temporal and spatial feature engineering, compact feature representations, SVM classification, and spatial feature weighting.
- Data augmentation: Experimental training-only landmark augmentation; results pending.
The strongest offline enhancement model currently achieves 76.19% training cross-validation accuracy and 71.43% diagnostic accuracy across eight signs. It has not yet been integrated into or evaluated with the webcam demo.
Original three-sign baseline (Milestone 3)
The notebook ASL_Recognition_Baseline.ipynb is an experimentation notebook, not a finished application. It classifies three signs (cousin, thin, before) using one representative frame per video, MediaPipe hand landmarks, and a KNN classifier. This original notebook does not use a live webcam.
Baseline results
Evaluation	Result
Held-out test set (12 videos, 4 per sign)	12/12 correct (100%), macro F1 = 1.00
Training-only 4-fold cross-validation, best K = 1	77.8% mean accuracy (std 13.6%)


Cross-validation accuracy by K (training set only):
K	Mean accuracy	Std
1	0.778	0.136
2	0.583	0.144
3	0.639	0.164
4	0.611	0.124
5	0.611	0.124
6	0.556	0.079
7	0.528	0.092
8	0.444	0.111
9	0.444	0.079
10	0.389	0.056


How to read these numbers. The test set contains only 12 videos, so a single mistake changes accuracy by about 8 percentage points. A perfect score on this small set does not establish perfect real-world recognition. Larger K values generally performed worse. The three-sign and eight-sign experiments have different classification tasks and should not be compared directly as equivalent benchmarks.
Dataset expansion experiment
The separate [dataset expansion notebook](notebooks/ASL_Recognition_Dataset_Expansion.ipynb) extends the vocabulary to eight signs. It selects examples across signers when metadata is available, checks usable videos per sign, requires at least 8 training and 2 held-out videos per sign, summarizes landmarks across five video positions, and compares KNN, RBF SVM, and Extra Trees using training-only macro-F1 cross-validation. Its evaluation is distinct from the original baseline and the recognition enhancement experiments below. It uses a signer-separated test split when possible.

The expansion notebook must be rerun in Colab to produce metrics for that implementation. Its source dataset limits the balanced sample to the least represented selected sign; improving data coverage requires more videos, ideally from more signers.
Recognition accuracy enhancement
The temporal and spatial enhancement notebook (ASL_Temporal_Spatial_Enhancement.ipynb) investigates whether improved feature representations and classifiers can increase eight-sign recognition accuracy. These experiments retain the same selected videos and evaluation assignments to support controlled comparisons.

Vocabulary: cousin, thin, before, cool, go, drink, computer, help.

Dataset: 112 videos (14 per sign), with 84 training videos and 28 diagnostic videos. All 112 videos produced usable hand landmarks. The experiments use four-fold cross-validation on the training set, with no signer metadata available in this dataset copy.
Feature engineering and classifier experiments
1. Temporal features: Sampled 10 video frames between 10% and 90% of each clip to capture changes in hand landmarks and wrist movement. The resulting high-dimensional representations performed worse than the original static baseline.
2. Spatial features: Added MediaPipe Pose Landmarker to capture wrist positions relative to the shoulder midpoint, wrist-to-nose distances, and inter-wrist distance. Positions are normalized by shoulder width.
3. Compact representations: Retained the original 126 static hand landmark features and added seven spatial features (133 total). A separate representation added 12 compact wrist-motion features (145 total).
4. Classifier comparison and dimensionality reduction: Compared KNN and RBF SVM using training-only cross-validation and explored PCA for high-dimensional temporal features. Imputation and scaling are fitted within training folds. PCA results are not reported here because numerical results have not been recorded in this summary.
5. Spatial feature weighting: Standardized hand and spatial features separately and tuned the spatial weight. A weight of 2 improved the best observed cross-validation score without increasing the feature count.
6. Landmark data augmentation: Added an experimental pipeline for Gaussian landmark noise, small hand rotations, spatial perturbations, and combinations of these transformations. Synthetic samples are generated only from the training portion of each cross-validation fold. Validation and diagnostic videos remain unaugmented. The effect on accuracy has not yet been established.
Feature representation results
Representation	Features	KNN CV accuracy	SVM CV accuracy
Static hand landmarks	126	63.10%	65.48%
Full temporal hand shape	1,512	44.0%	—
Full temporal + spatial	1,533	46.4%	—
Full temporal + spatial + wrist motion	1,557	42.9%	—
Static + spatial	133	64.3%	71.43%
Static + spatial + compact motion	145	60.7%	69.0%
Weighted static + spatial	133	—	76.19%


A dash indicates that a result is not reported here. The high-dimensional temporal representations did not improve performance on this small dataset. Compact spatial features and SVM performed better in the current cross-validation experiments; these findings do not establish that temporal information is inherently unhelpful for ASL recognition.
Leading model comparison
Model	CV accuracy	Diagnostic accuracy	Correct diagnostic predictions
Eight-sign static KNN baseline	63.10%	67.86%	19/28
Static + Spatial SVM	71.43%	64.29%	18/28
Weighted Spatial SVM	76.19%	71.43%	20/28


The weighted spatial SVM improved cross-validation accuracy by 13.09 percentage points and diagnostic accuracy by 3.57 percentage points relative to the eight-sign static KNN baseline. Its cross-validation standard deviation decreased from 14.0 to 8.91 percentage points.
Best observed model configuration
Parameter	Value
Classifier	Support Vector Machine (SVM)
Kernel	RBF
C	10
gamma	scale
Static hand features	126
Body-relative spatial features	7
Total features	133
Spatial weight	2 (applied after standardization)
Cross-validation folds	4


Evaluation caveat: The same cross-validation folds have been used for repeated model selection, and the diagnostic set has been examined across multiple experiments. These results are preliminary and are not an unbiased estimate of real-world accuracy. The diagnostic gain over KNN is one additional correct prediction. A fresh signer-independent test set is needed to verify generalization.
Data augmentation experiment (in progress)
The augmentation experiment keeps the weighted spatial SVM architecture fixed and compares 0, 1, 3, 5, and 10 synthetic copies per original training sample. It also tests different perturbation strengths. The initial settings use landmark noise with standard deviation 0.01, rotations up to 5 degrees, and spatial noise with standard deviation 0.02 in shoulder-width units. Missing hand observations are preserved. Wrist-to-nose distances are retained as an approximation during spatial perturbation because the original nose coordinates are not stored in the feature vector.

Augmentation increases the number of training rows, not the number of independent videos or signers. Final augmentation metrics are pending.
Real-time webcam demo
The existing dataset expansion notebook creates the eight-sign model used by scripts/live_webcam.py. The model artifact is not committed to the repository.
1. Rerun notebooks/ASL_Recognition_Dataset_Expansion.ipynb, then download the results ZIP from the notebook's final cell.
2. Copy asl_model.pkl from the ZIP into artifacts/asl_model.pkl.
3. In a local Python 3.10–3.12 environment, install project dependencies with pip install -r requirements.txt.
4. Run python scripts/live_webcam.py. The script downloads the MediaPipe hand-landmarker task file into artifacts/ on first use and opens the default camera. Press Q or Esc in the camera window to quit.
If the script says the model does not provide predict_proba(), the file in artifacts/asl_model.pkl may be an older export. Rerun the expansion notebook through its final download cell and replace that file with the newly downloaded model. The export cell checks that the selected model supports probability estimates before saving. Do not just set an SVM's probability option after loading it; that calibration is learned during fitting.

The notebook records its scikit_learn_version in experiment_settings.json. Pickled scikit-learn models should be loaded with the same scikit-learn version used to train them. If you see an InconsistentVersionWarning, install that recorded version in the environment used to run the webcam (for example, pip install "scikit-learn==1.6.1" if the settings file says 1.6.1), then rerun the webcam. The warning alone does not cause the missing-`predict_proba()` error; replacing a stale model addresses that separate problem.

The live demo collects five hand-landmark frames over roughly one second, matching the expansion model's 252-feature input. It overlays the predicted sign and highest class probability. That probability is an estimate, not a guarantee of correctness or a fully calibrated confidence score. To display “Uncertain” below a threshold, for example, run python scripts/live_webcam.py --min-confidence 0.55 and tune the threshold using validation examples. The webcam loop is for isolated signs, not continuous sentence recognition.

Compatibility note: The new weighted spatial SVM uses 133 features, including MediaPipe pose landmarks, and is not a drop-in replacement for the existing 252-feature webcam model. Integrating it requires matching preprocessing and feature extraction, including the spatial features and frame selection, and adapting probability-based inference or training a probability-enabled model. The experimental model export also uses a custom feature-weighting function that must be available when loading the pipeline.
Original baseline pipeline
1. Load data. Download the WLASL video dataset from Kaggle (waseemnagahhenes/sign-language-dataset-wlasl-videos) with kagglehub. This copy has 12,505 videos across 2,000 signs, organized as one folder per sign, with no JSON annotation files and therefore no signer metadata.
2. Select a balanced subset. Take the 3 signs with the most videos (each with at least 12) and sample the same number of videos per sign (16 each, 48 total). With the current Kaggle copy these are cousin, thin, and before; if the source changes, the selection can change.
3. Extract landmarks. For each video, inspect frames at 40%, 50%, and 60% of its length with the MediaPipe Hand Landmarker (up to 2 hands, 21 landmarks each, (x, y, z) per landmark) and keep the frame with the most detected hands. Subtract the wrist position and divide by the largest wrist-to-landmark distance in the image plane. A missing second hand is zero-filled. This gives 126 features per video (2 × 21 × 3). All 48 videos produced usable landmarks.
4. Split. One video is one row, so frames from the same video never land in both train and test. Stratified 75/25 split: 36 training and 12 test videos.
5. Train and evaluate. A StandardScaler + KNeighborsClassifier pipeline. K is chosen from 1–10 by stratified 4-fold cross-validation on the training set only (ties go to the smaller K), then the final model is fit on all training videos and evaluated on the test videos. Metrics: accuracy, per-sign precision/recall/F1, and a confusion matrix.
Known limitations
- Very small datasets. The original baseline uses 48 videos; the enhancement experiment uses 112 videos, with only 28 diagnostic examples.
- No signer information in the reduced Kaggle copy. Splits are by video rather than signer when metadata is unavailable. The same signer or recording setup may appear in training and evaluation data, potentially inflating accuracy.
- Limited motion modeling. The strongest enhancement model still uses one representative frame. Temporal representations were explored but have not improved the best observed results.
- Hand ordering and detection. The original static hand slots use image left-to-right ordering, while spatial features use predicted handedness. Missing hands and detection errors can affect recognition.
- Limited vocabulary. Eight signs do not represent the full complexity of ASL, including facial expressions and continuous signing.
- Repeated model selection. The enhancement CV and diagnostic results require confirmation on fresh unseen signers.
- Video vs. webcam. A live demo exists for the separate expansion model, but the enhanced weighted spatial model has not been integrated or evaluated on live webcam input.
Running the notebooks
Use Google Colab (the badge above opens the original baseline notebook). The first cell installs dependencies:
%pip -q install mediapipe opencv-python-headless scikit-learn pandas matplotlib seaborn kagglehub tqdm joblib
Run the cells from top to bottom. The dataset download is about 4.9 GB. The original baseline settings are:
Setting	Default	Meaning
NUM_SIGNS	3	Number of signs to classify
MIN_VIDEOS_PER_SIGN / MAX_VIDEOS_PER_SIGN	12 / 25	Eligibility threshold and per-sign cap
TEST_SIZE	0.25	Fraction of videos held out for testing
K_VALUES / CV_FOLDS	1–10 / 4	KNN neighbor counts compared and CV folds
SAMPLE_POSITIONS	0.4, 0.5, 0.6	Relative video positions inspected for landmarks
RANDOM_SEED	42	Seed for sampling and splits


For the recognition enhancement experiments, open ASL_Temporal_Spatial_Enhancement.ipynb and run its cells in order, including the compact feature, spatial weighting, and augmentation sections where present. The enhancement run described above uses eight signs and 14 videos per sign.
Generated outputs
The notebooks write outputs to /content/asl_outputs in Colab, which is erased when the session ends. Run the final cell to download them as a ZIP.
Original baseline outputs
File	Contents
asl_landmarks.csv	Extracted landmark features, one row per video
asl_knn_cross_validation.csv / .png	Cross-validation results and plot
asl_test_predictions.csv	Per-video test predictions
asl_evaluation_results.csv	Per-sign precision, recall, F1
asl_confusion_matrix.png	Confusion matrix on held-out videos
asl_knn_model.pkl	Fitted scaler + KNN model
experiment_settings.json	Settings used for the run


Enhancement experiment outputs
These files are generated by the corresponding enhancement cells when run:
File	Contents
compact_model_comparison.csv / .png	Compact feature, PCA, and classifier comparisons
compact_confusion_matrix.png	Diagnostic confusion matrix for the selected compact model
compact_best_model.pkl	Selected compact model from Experiment 3
compact_experiment_metadata.json	Model configuration and evaluation metrics
augmentation_results.csv	Augmentation method and quantity comparison
augmentation_strength_results.csv	Perturbation strength comparison
augmentation_comparison.png	Augmentation cross-validation plot
augmentation_confusion_matrix.png	Diagnostic confusion matrix for the augmentation experiment winner
updated_model_comparison.csv	Comparison of leading models
augmentation_experiment_model.pkl	Selected augmentation experiment model (or unaugmented fallback)


Next steps
- Complete the landmark augmentation experiments and document their results.
- Investigate compact hand shape features such as finger joint angles and fingertip distances.
- Increase the number and diversity of source videos per sign and obtain signer metadata.
- Evaluate the selected model on a fresh signer-independent test set, with more stable validation estimates.
- Expand the vocabulary from eight to thirteen signs and measure how accuracy changes.
- Integrate the best validated feature representation into the real-time webcam pipeline and evaluate live recognition.
- Revisit temporal modeling as more training data becomes available.
