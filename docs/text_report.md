# Part C — Ticket classification

Preprocessed all 900 supplied tickets and compared TF-IDF/logistic regression with MiniLM/PyTorch using the same stratified split.

## C1 — Ticket preprocessing

### Method

Implemented `clean_text(s)` and `preprocess(s)` in `src/text.py`. Both return lists of lowercase alphabetic tokens. Removed URLs, complete order references, mentions and whole hashtags before punctuation and digits, then tokenized. Normalized negative contractions during punctuation handling to preserve `not`. Rejected non-string inputs and returned an empty list for blank or noise-only text.

Used the pinned scikit-learn English stop-word list, retaining `no`, `nor`, `not`, `never`, `cannot`, `neither` and `without`, then NLTK Porter stemming in `NLTK_EXTENSIONS` mode. Porter needs no downloaded corpus and groups related word forms for routing; some stems are not dictionary words. Compared three actual corpus words with manually specified contextual lemma forms, rather than claiming an automatic lemmatizer run.

Retained `lightly_clean_text(s)` as an unstemmed string with stop words for later embeddings. Kept original messages for future order-ID extraction because all cleaned representations deliberately remove those references. English a-z tokenization and removal of complete hashtags can lose information; retaining negation does not guarantee complete preservation of meaning.

### Results

Processed all 900 tickets in memory, preserving ticket IDs, order IDs, labels and the canonical CSV. Did not fit a vectorizer or model.

#### Five original and cleaned examples

The cleaned column is the lowercase alphabetic token list joined with spaces; the preprocessed column additionally removes stop words and applies Porter stemming.

| ticket_id | ticket_text                                                                                                        | cleaned                                                                                         | preprocessed                                 |
| --------- | ------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------- | -------------------------------------------- |
| T0545     | I was promised a refund but nothing has come back to my account, very disappointed!!!                              | i was promised a refund but nothing has come back to my account very disappointed               | promis refund come account disappoint        |
| T0261     | incomplete order delivered, the raita is absent https://help.example.com/t/6474                                    | incomplete order delivered the raita is absent                                                  | incomplet order deliv raita absent           |
| T0542     | how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456 | how many more days will the refund take to reflect also why is my dinner so delayed please help | day refund reflect dinner delay help         |
| T0814     | kyc verification is stuck and I cannot continue @support #worstservice                                             | kyc verification is stuck and i cannot continue                                                 | kyc verif stuck cannot continu               |
| T0137     | MY ORDER IS VERY LATE, IT WAS SUPPOSED TO ARRIVE 49 MINUTES AGO, VERY DISAPPOINTED order #ORD003975                | my order is very late it was supposed to arrive minutes ago very disappointed                   | order late suppos arriv minut ago disappoint |

#### Stemming versus contextual lemma forms

| corpus_word | porter_stem | contextual_lemma | lemma_method                       | tickets_containing_word | example_ticket_id |
| ----------- | ----------- | ---------------- | ---------------------------------- | ----------------------- | ----------------- |
| quality     | qualiti     | quality          | noun: singular dictionary headword | 39                      | T0390             |
| delivered   | deliv       | deliver          | verb: past tense to base form      | 43                      | T0161             |
| promised    | promis      | promise          | verb: past tense to base form      | 54                      | T0545             |

Chose NLTK Porter stemming in NLTK_EXTENSIONS mode because it groups related routing terms deterministically without external corpora. Selected these words from actual cleaned tickets and manually specified their contextual English dictionary lemma forms and parts of speech; did not run a lemmatizer. The table reports ticket frequency, not token frequency. Porter can produce nonwords such as qualiti and promis.

#### Limitations

Used English a-z tokens. Removed entire hashtags and order references, and punctuation removal loses some structure. Expanded negative contractions before stripping apostrophes, but this cleaning is not a complete language parser. Kept original messages for future order-ID extraction; cleaned text cannot replace them. These deterministic rules use no learned corpus statistics. Did not build BoW/TF-IDF matrices, split tickets or train classifiers in C1.

## C2 — BoW and TF-IDF

### Method

Used the C1 token lists to build sparse unigram count and TF-IDF matrices over all 900 tickets for descriptive analysis. Calculated zero percentage as `100 * (1 - nonzero_cells / (rows * columns))`. The classifier below uses a fresh training-only vectorizer, not these full-corpus matrices.

Implemented `tfidf_manual(corpus, doc_index, term)` using term count divided by document length and `ln(N / df)`, with no smoothing or normalization. Ranked terms by descending score and alphabetically on ties.

<!-- C2-RESULTS:START -->

### Results

Built full-corpus BoW and TF-IDF matrices from 900 C1-preprocessed token-list documents for descriptive analysis only. Retained ticket row order and kept canonical raw data unchanged. No classifier was trained.

Environment: Python 3.11.9; pandas 3.1.1; scikit-learn 1.9.1; NLTK 3.10.4

#### Matrix comparison

Used word unigrams and a module-level callable analyzer that preserves the supplied C1 tokens without additional tokenization. Counted actual nonzero cells without converting sparse matrices to dense arrays.

| representation | shape      | rows | columns | vocabulary_size | nonzero_cells | zero_percentage |
| -------------- | ---------- | ---- | ------- | --------------- | ------------- | --------------- |
| BOW            | (900, 174) | 900  | 174     | 174             | 6288          | 95.984674       |
| TFIDF          | (900, 174) | 900  | 174     | 174             | 6288          | 95.984674       |

Calculated zero percentage as 100 * (1 - nonzero_cells / (rows * columns)). Defined zero percentage as 0.0 for zero-size shapes. Vocabulary size and sparsity describe the feature representation, not routing quality.

#### Manual TF-IDF arithmetic

Selected ticket **T0545** at zero-based corpus index **0**: I was promised a refund but nothing has come back to my account, very disappointed!!!

Preprocessed tokens: promis refund come account disappoint

For the exact preprocessed term **refund**:

- Term count = 1; total document tokens = 5.
- Corpus documents N = 900; documents containing the term df = 129.
- TF = 1 / 5 = 0.2000000000.
- IDF = ln(900 / 129) = 1.9425823590.
- TF-IDF = (1 / 5) * ln(900 / 129) = **0.3885164718**.

Used natural logarithms, with no smoothing, added IDF constant or normalization. The result matches tfidf_manual(corpus, doc_index, term) using full precision.

#### Five highest-scoring manual terms

| term       | term_count | document_frequency | tf       | idf      | tfidf    |
| ---------- | ---------- | ------------------ | -------- | -------- | -------- |
| come       | 1          | 25                 | 0.200000 | 3.583519 | 0.716704 |
| promis     | 1          | 54                 | 0.200000 | 2.813411 | 0.562682 |
| account    | 1          | 66                 | 0.200000 | 2.612740 | 0.522548 |
| disappoint | 1          | 71                 | 0.200000 | 2.539715 | 0.507943 |
| refund     | 1          | 129                | 0.200000 | 1.942582 | 0.388516 |

Ranked unique terms by descending manual TF-IDF, then alphabetically for exact ties.

#### Library distinction and limits

Configured library TF-IDF with raw counts, smooth_idf=True and L2 normalization: IDF = ln((1 + N) / (1 + df)) + 1, followed by normalization of each document vector. Library weights therefore need not equal the required manual scores. BoW contains counts; neither representation uses labels or order identifiers.

Defined empty/absent-term scores, empty-document scores, and an empty-corpus score at index zero as zero. Empty documents still count in N. Matched terms exactly to supplied tokens; rejected malformed inputs and invalid indices. Did not reuse the descriptive full-corpus vocabularies for classifier training. C3 class balance and C4-C6 classification work remain outside this C2 task.

<!-- C2-RESULTS:END -->

## C3 — Class balance

### Method

Counted all 900 original category labels without deduplication, relabelling or resampling. Each of the six categories contains 150 tickets.

<!-- C3-RESULTS:START -->

### Results

Counted the original category labels across 900 tickets without deduplicating, dropping, relabelling or resampling rows. Retained the six labels in the original brief's order.

| category              | count | percentage |
| --------------------- | ----- | ---------- |
| late_delivery         | 150   | 16.666667  |
| wrong_or_missing_item | 150   | 16.666667  |
| payment_failure       | 150   | 16.666667  |
| refund_status         | 150   | 16.666667  |
| food_quality          | 150   | 16.666667  |
| app_or_account        | 150   | 16.666667  |

Total tickets = 900. Calculated each percentage as 100 * category count / total ticket count.

The six categories have equal corpus counts. No class resampling was performed. Corpus balance alone does not establish predictive performance or remove synthetic-template limitations. Later classifier work must retain the prescribed stratified split; no ticket split or classifier fitting occurred in C3.

<!-- C3-RESULTS:END -->

## C4 — TF-IDF + logistic regression

### Method

Used a stratified 80/20 split with `random_state=42`: 720 training tickets and 180 test tickets, with 120/30 examples per class. IDs served only to track membership.

Fitted a pipeline containing Porter preprocessing, unigram/bigram TF-IDF with smoothed IDF and L2 normalization, and logistic regression (`C=1.0`, `solver=lbfgs`, `max_iter=2000`, seed 42). Learned vocabulary and IDF from training tickets only. Used no scaler for normalized sparse features.

Saved the fitted pipeline to `models/ticket_tfidf_v1.pkl` and the split membership/metadata to `data/processed/ticket_split.csv` and `ticket_split_metadata.json`. The MLP used these same IDs. Evaluated per-class precision, recall and F1, macro-F1, and all 36 confusion counts on the holdout.

<!-- C4-RESULTS:START -->

### Results

Fitted a fresh TF-IDF/logistic pipeline on 720 training tickets. Used the seed-42 stratified 80/20 split; evaluated the same 180 held-out tickets without refitting or changing settings from their results.

Environment: Python 3.11.9; pandas 3.1.1; scikit-learn 1.9.1; NLTK 3.10.4

#### Fixed split counts

| category              | train | test |
| --------------------- | ----- | ---- |
| late_delivery         | 120   | 30   |
| wrong_or_missing_item | 120   | 30   |
| payment_failure       | 120   | 30   |
| refund_status         | 120   | 30   |
| food_quality          | 120   | 30   |
| app_or_account        | 120   | 30   |

Retained ticket IDs for membership only; passed raw ticket_text to the pipeline and category as the training target. Applied the importable C1 preprocess tokenizer inside a fresh vectorizer, with word unigrams/bigrams, smoothed IDF and L2 normalization. Used logistic regression C=1.0, solver=lbfgs, max_iter=2000 and random_state=42. No C2 descriptive vocabulary was reused.

Fitted vocabulary features = 791. Logistic iterations = [21]. Fitted the vectorizer and classifier on training tickets only.

#### Held-out per-class metrics

| category              | precision | recall   | f1       | support |
| --------------------- | --------- | -------- | -------- | ------- |
| late_delivery         | 0.966667  | 0.966667 | 0.966667 | 30      |
| wrong_or_missing_item | 0.935484  | 0.966667 | 0.950820 | 30      |
| payment_failure       | 0.937500  | 1.000000 | 0.967742 | 30      |
| refund_status         | 0.964286  | 0.900000 | 0.931034 | 30      |
| food_quality          | 1.000000  | 0.900000 | 0.947368 | 30      |
| app_or_account        | 0.906250  | 0.966667 | 0.935484 | 30      |

Test macro-F1 = **0.9498525082**. Required macro-F1 >= 0.85: **PASS**.

#### Full confusion matrix

| actual_category       | late_delivery | wrong_or_missing_item | payment_failure | refund_status | food_quality | app_or_account |
| --------------------- | ------------- | --------------------- | --------------- | ------------- | ------------ | -------------- |
| late_delivery         | 29            | 0                     | 0               | 0             | 0            | 1              |
| wrong_or_missing_item | 1             | 29                    | 0               | 0             | 0            | 0              |
| payment_failure       | 0             | 0                     | 30              | 0             | 0            | 0              |
| refund_status         | 0             | 1                     | 1               | 27            | 0            | 1              |
| food_quality          | 0             | 1                     | 0               | 1             | 27           | 1              |
| app_or_account        | 0             | 0                     | 1               | 0             | 0            | 29             |

Rows are actual categories; columns are predicted categories. Every row sum matches its true test count.

#### Artifacts and limits

Saved models/ticket_tfidf_v1.pkl, data/processed/ticket_split.csv and data/processed/ticket_split_metadata.json. Reloaded split IDs and all held-out predicted labels match.

Saved split membership is intended for reuse by C5. Kept the original six-label report order even when the estimator stores classes alphabetically. These data are synthetic and templated, so repeated phrasing can make random holdout performance optimistic. Did not tune against test results or implement the C6 router in C4.

<!-- C4-RESULTS:END -->

## C5 — MiniLM + PyTorch classifier

### Method

Encoded lightly cleaned, unstemmed tickets with the cached CPU `all-MiniLM-L6-v2` model, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Kept stop words for embeddings and checked that the matrix had 384 columns and finite values. MiniLM weights were not fine-tuned. Used the exact C4 train/test ticket IDs.

Trained `Linear(384,128) → ReLU → Dropout(0.2) → Linear(128,6)` for 100 epochs, with integer labels, raw logits and `CrossEntropyLoss`. Used Adam at learning rate 0.001, batch size 32 and seed 42. Each batch cleared gradients, ran the forward pass, calculated loss, backpropagated and updated parameters in that order. Dropout reduced hidden-feature coadaptation on the small corpus. Recorded sample-weighted training loss every ten epochs.

Evaluated with `eval()` and `torch.no_grad()`. Saved weights in `models/ticket_mlp_v1.pt`; `models/ticket_mlp_v1.json` records architecture, labels, split IDs, encoder revision, settings, versions and losses. Kept downloaded encoder files outside Git. Reloaded probabilities agreed within absolute tolerance `1e-7` with `rtol=0`.

<!-- C5-RESULTS:START -->

### Results

Encoded lightly cleaned, unstemmed ticket text with sentence-transformers/all-MiniLM-L6-v2 on CPU and asserted the full embedding shape **(900, 384)**. Retained stop words and word forms; did not fine-tune MiniLM. Resolved encoder revision: 1110a243fdf4706b3f48f1d95db1a4f5529b4d41. Environment: Python 3.11.9; torch 2.9.1+cpu; sentence-transformers 3.4.1; transformers 4.48.3; NumPy 2.4.6

Reused C4's exact saved ticket IDs: 720 training and 180 test tickets. Integer label indices follow the original brief's six-category order. The ID mapping, not a second random split, selected embedding rows.

#### Training setup

Used Linear(384,128) -> ReLU -> Dropout(0.2) -> Linear(128,6), returning raw logits. Applied nn.CrossEntropyLoss to those logits and torch.long class indices. Used Adam at learning rate 0.001, batch size 32, seed 42, 100 epochs and 1 CPU compute thread during training. Dropout regularizes hidden-feature coadaptation on the small synthetic corpus.

Executed the required order in every batch: clear gradients, forward pass, compute loss, backward pass, optimizer step. All neural-network training was executed manually; the test partition did not participate in training.

#### Training loss every ten epochs

| epoch | training_loss |
| ----- | ------------- |
| 10    | 0.142646      |
| 20    | 0.059933      |
| 30    | 0.032329      |
| 40    | 0.022171      |
| 50    | 0.014579      |
| 60    | 0.011657      |
| 70    | 0.009100      |
| 80    | 0.005167      |
| 90    | 0.005377      |
| 100   | 0.004858      |

Recorded sample-weighted mean training-mode loss.

#### Evaluation-mode train/test comparison

| partition | evaluation_loss | macro_f1 |
| --------- | --------------- | -------- |
| train     | 0.002503        | 1.000000 |
| test      | 0.054212        | 0.977866 |

#### Held-out per-class metrics

| category              | precision | recall   | f1       | support |
| --------------------- | --------- | -------- | -------- | ------- |
| late_delivery         | 1.000000  | 0.966667 | 0.983051 | 30      |
| wrong_or_missing_item | 1.000000  | 1.000000 | 1.000000 | 30      |
| payment_failure       | 0.967742  | 1.000000 | 0.983607 | 30      |
| refund_status         | 0.966667  | 0.966667 | 0.966667 | 30      |
| food_quality          | 1.000000  | 0.966667 | 0.983051 | 30      |
| app_or_account        | 0.935484  | 0.966667 | 0.950820 | 30      |

Test macro-F1 = **0.9778657652**. The brief specifies no minimum MLP score.

#### Full held-out confusion matrix

| actual_category       | late_delivery | wrong_or_missing_item | payment_failure | refund_status | food_quality | app_or_account |
| --------------------- | ------------- | --------------------- | --------------- | ------------- | ------------ | -------------- |
| late_delivery         | 29            | 0                     | 0               | 0             | 0            | 1              |
| wrong_or_missing_item | 0             | 30                    | 0               | 0             | 0            | 0              |
| payment_failure       | 0             | 0                     | 30              | 0             | 0            | 0              |
| refund_status         | 0             | 0                     | 0               | 29            | 0            | 1              |
| food_quality          | 0             | 0                     | 0               | 1             | 29           | 0              |
| app_or_account        | 0             | 0                     | 1               | 0             | 0            | 29             |

Rows are actual categories; columns are predictions. Evaluation used eval() and torch.no_grad(), with dropout disabled and no parameter updates. Per-class F1 bars and the confusion heatmap accompany the numerical tables.

#### Loss and overfitting discussion

Recorded training loss decreased from 0.142646 at epoch 10 to 0.004858 at epoch 100, indicating improved fit over the logged interval. Evaluation-mode train/test macro-F1 were 1.000000 and 0.977866 (gap 0.022134); the higher training score is consistent with a generalization gap, while synthetic templates limit this diagnosis.

#### Saved weights and limits

Saved models/ticket_mlp_v1.pt and models/ticket_mlp_v1.json; split IDs match and reload maximum probability difference = 0.

Kept downloaded MiniLM files in the ignored/shared HF cache rather than Git. Saved metadata records encoder provenance, architecture, label order, split IDs, training configuration and the actual loss log. These synthetic/template results do not establish real-world performance. The classifier comparison and routing results follow below.

<!-- C5-RESULTS:END -->

## C6 — Compare, analyse and route

### Method

Compared both saved classifiers on the same 180 held-out tickets. Selected the higher macro-F1 model for routing, with TF-IDF preferred on an exact tie. This assignment-prescribed test-based choice may make the reported routing estimate optimistic.

Selected five distinct errors in holdout order, starting with MLP errors and adding a TF-IDF error. The likely-cause notes describe ambiguity and vocabulary overlap; they are not causal explanations. Saved the chosen classifier and artifact fingerprints in `models/ticket_routing.json`. `src.text.classify_ticket(text)` loads that choice and returns its class and finite probability without fitting or downloading a model.

### Results

<!-- C6-RESULTS:START -->

Compared both saved classifiers on the same 180 held-out ticket IDs, without training, tuning or changing model settings. TFIDF denotes the C4 TF-IDF/logistic pipeline; MLP denotes the C5 MiniLM/PyTorch network with the recorded encoder revision and lightly cleaned unstemmed inputs.

#### Macro-F1 and all per-class F1 values

| classifier | macro_f1 | late_delivery | wrong_or_missing_item | payment_failure | refund_status | food_quality | app_or_account |
| ---------- | -------- | ------------- | --------------------- | --------------- | ------------- | ------------ | -------------- |
| tfidf      | 0.949853 | 0.966667      | 0.950820              | 0.967742        | 0.931034      | 0.947368     | 0.935484       |
| mlp        | 0.977866 | 0.983051      | 1.000000              | 0.983607        | 0.966667      | 0.983051     | 0.950820       |

#### Five distinct wrong test tickets and likely causes

Selected the better classifier's errors first, then distinct errors from the other classifier in saved holdout order. Actual wrong-prediction counts: TFIDF = 9; MLP = 4.

| classifier | ticket_id | ticket_text                                                                                                                                                  | true_category  | predicted_category    | likely_cause                                                                                                                                 |
| ---------- | --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------- | --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| mlp        | T0514     | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status  | app_or_account        | The secondary app-crash/cart complaint plausibly distracts from the primary cancelled-order refund-status complaint.                         |
| mlp        | T0646     | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!                  | food_quality   | refund_status         | Two valid intents compete: cold/stale food is the primary label, while the secondary promised-refund/account wording suggests refund status. |
| mlp        | T0091     | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank                           | late_delivery  | app_or_account        | Tracker-stuck wording overlaps app-failure language, and the secondary promo-code/blank-screen complaint reinforces the app/account route.   |
| mlp        | T0756     | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761                       | app_or_account | payment_failure       | The secondary wallet-payment/money-gone complaint plausibly dominates the primary delivery-address update failure.                           |
| tfidf      | T0596     | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!                    | refund_status  | wrong_or_missing_item | Concrete wrong-item/missing-side wording in the secondary complaint may outweigh the primary cancelled-order refund-status wording.          |

These are descriptive hypotheses about ambiguity, secondary complaints and vocabulary overlap, not proven causal explanations. No error example was hard-coded into inference and no settings were changed using these tickets.

#### Routing choice and acceptance example

Selected MiniLM + MLP for its higher measured held-out macro-F1, accepting the cached CPU encoder dependency. Saved classifier identifier: **mlp**.

Selected on the test set as explicitly required by C6; this selection can make the reported winning score optimistic and is not a fresh generalization estimate. Confidence is the selected class's predict_proba/softmax value and is not a calibrated guarantee.

Input: `my order has not arrived and it is late`. Prediction: **late_delivery**, confidence **0.9999876022**.

Routing metadata binds both model artifacts and the saved split contract. Text-file fingerprints normalize CRLF/LF for portable checkouts; binary weights are hashed byte-for-byte. Choices/models are cached in-process. After an intentional artifact replacement, restart Python or clear the routing cache and explicitly review/export a new choice; stale dependencies are rejected on load.

<!-- C6-RESULTS:END -->
