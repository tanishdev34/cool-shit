---
tags: [ml, viva, questions, revision]
cssclasses: [ml-viva-qa]
---
# ML Viva Questions

Use these as spoken answers. Start with the first sentence, then explain how it works or give the example if your examiner asks a follow-up.

## Jump to an assignment

- [[#Assignment 1 — Naive Bayes and Decision Trees]] · [[Assignment 1 - Naive Bayes and Decision Trees|Implementation notes]]
- [[#Assignment 2 — SVM, KNN, MLP and Random Forest]] · [[Assignment 2 - SVM KNN and More|Implementation notes]]
- [[#Assignment 3 — HMM, CNN and RNN]] · [[Assignment 3 - HMM CNN RNN|Implementation notes]]
- [[#Assignment 4 — Clustering]] · [[Assignment 4 - Clustering|Implementation notes]]
- [[Assignment 5 - Reinforcement Learning|Assignment 5 — Reinforcement Learning]]

## Assignment 1 — Naive Bayes and Decision Trees

> [!WARNING]
> **1. How does Naive Bayes make a prediction? What makes it “naive”?**

> [!TIP] Answer
> “I start with how common each class is, which is the prior. For each class, I combine that prior with how likely the observed feature values are in that class. The naive assumption is that the features are independent **given the class**, so I can multiply their individual likelihoods. In code we usually add log probabilities for numerical stability and choose the class with the highest score.”

> [!WARNING]
> **2. What is the difference between Gaussian, Multinomial and Bernoulli Naive Bayes?**

> [!TIP] Answer
> “I use Gaussian NB for continuous measurements, like petal length. It estimates a mean and variance for each feature in each class. Multinomial NB uses nonnegative counts or count-like values, such as how many times words occur. Bernoulli NB uses binary features and models both presence and absence. I choose based on what a feature value represents.”

> [!WARNING]
> **3. How did you prepare the features for the three variants?**

> [!TIP] Answer
> “In my assignment I standardized the Gaussian inputs. Multinomial used the raw nonnegative features because standardization would introduce negatives. For Bernoulli I used Min-Max scaling and a threshold of 0.3 for breast cancer. The reported Iris run used `binarize=None`, which skips thresholding. To use the usual Bernoulli interpretation on new data, I would give it actual binary inputs or set an explicit threshold.”

> [!WARNING]
> **4. What do `alpha` and `var_smoothing` control?**

> [!TIP] Answer
> “`alpha` adds pseudocounts in Multinomial or Bernoulli NB, so an event the model never saw does not get probability zero. Too much smoothing makes real frequency differences less noticeable. Gaussian NB instead uses `var_smoothing` to add a small amount to the variance estimates so nearly constant features do not produce unstable likelihoods.”

> [!WARNING]
> **5. How does a decision tree choose its next split?**

> [!TIP] Answer
> “The tree tries splitting on a feature and threshold, for example petal width below a certain value. For each candidate it compares the parent impurity with the weighted impurity of the two children. It takes the split with the greatest improvement among the candidates it evaluated. A leaf predicts the most common class among the training rows that reach it.”

> [!WARNING]
> **6. What is the difference between Gini and entropy? What is information gain?**

> [!TIP] Answer
> “Both tell me how mixed the classes in a node are. Gini is `1 − sum(p²)`, and entropy is `−sum(p log₂ p)`. Both are zero for a pure node. With entropy, information gain is the parent's entropy minus the sample-weighted entropy of its children. A larger gain means the split gave me purer groups.”

> [!WARNING]
> **7. What do `max_depth`, `min_samples_split`, `min_samples_leaf` and `max_features` do?**

> [!TIP] Answer
> “`max_depth` limits how far the tree grows. `min_samples_split` controls whether a node has enough rows to even try a split. `min_samples_leaf` sets the minimum size each resulting leaf must have. `max_features` limits how many features are considered for each split. These settings can make the tree less sensitive to noise, but overly strict settings can make it underfit.”

> [!WARNING]
> **8. When would you choose a decision tree over Naive Bayes? Does a tree need scaling?**

> [!TIP] Answer
> “I would use a tree when I want the model to learn feature interactions and show its decisions as readable rules. A tree uses thresholds on one feature at a time, so standardizing usually preserves the same possible splits. Naive Bayes is a fast baseline when the chosen feature representation suits its assumptions. A deep tree can overfit more easily, especially on a small dataset.”

> [!WARNING]
> **9. Why split and stratify before fitting a scaler or choosing parameters?**

> [!TIP] Answer
> “I used a stratified 80:20 split with seed 42. Stratification keeps the class proportions similar and the seed lets me repeat the split. I learn the scaler's statistics on training rows and reuse those statistics on test rows. During cross-validation, the same rule applies inside each fold, so I put the scaler and classifier in a pipeline.”

> [!WARNING]
> **10. How did you tune the models? What would you do if the lab only asks for fixed settings?**

> [!TIP] Answer
> “I compared candidate settings using five-fold accuracy on the training set, then refitted the winner on all training rows and evaluated on the held-out set. For a short lab program I can directly use a known configuration, like Gaussian NB with `var_smoothing=1e-9` or the breast cancer Gini tree with `max_depth=4`. I state the data and split when reporting the score.”

> [!WARNING]
> **11. How do you read a confusion matrix? Which error matters for breast cancer?**

> [!TIP] Answer
> “Rows are actual labels and columns are predictions, so the diagonal gives the correct counts. If I treat malignant as the positive class, actual malignant predicted benign is a false negative. I check the label mapping first because in scikit-learn's breast cancer dataset malignant is label 0. Malignant recall tells me how many malignant cases the model actually found.”

> [!WARNING]
> **12. Explain accuracy, precision, recall, F1 and weighted averaging.**

> [!TIP] Answer
> “Accuracy is the fraction of all predictions I got right. Precision asks how many predicted positives are actually positive, and recall asks how many actual positives I found. F1 is the harmonic mean of precision and recall. A weighted average weights each class by how many actual examples it has, so I still check individual class scores if one class is easy to miss.”

> [!WARNING]
> **13. What can you read from a decision tree diagram?**

> [!TIP] Answer
> “At a node I can read the feature and threshold, the impurity, the number of samples and the predicted class. Starting at the root, I follow the branch that matches each threshold until I reach a leaf. A deep tree with very small leaves can be fitting narrow cases, so I compare training and validation scores to check.”

## Assignment 2 — SVM, KNN, MLP and Random Forest

> [!WARNING]
> **1. What does an SVM do, and what are support vectors?**

> [!TIP] Answer
> “An SVM learns a decision boundary while trying to keep a wide gap between the classes. A soft-margin SVM allows some points inside the margin or on the wrong side. Support vectors are the training points with nonzero influence on the boundary. They're often the harder points near or inside the margin.”

> [!WARNING]
> **2. What is a kernel function? Why use the kernel trick?**

> [!TIP] Answer
> “A kernel gives the inner product of two examples in a feature space. The trick is that I can calculate that inner product directly without constructing all those extra features. A linear boundary in the transformed space can look curved in the original inputs. The RBF kernel is an example where nearby points have higher similarity.”

> [!WARNING]
> **3. How do linear, polynomial, RBF and sigmoid kernels differ?**

> [!TIP] Answer
> “Linear uses a dot product and gives a straight boundary in the original feature space. Polynomial introduces feature interactions controlled by its degree. RBF similarity decays with squared Euclidean distance, which lets the model learn flexible local boundaries. The sigmoid kernel applies a tanh-shaped transform to a scaled dot product. The best choice depends on the data and the settings.”

> [!WARNING]
> **4. What do `C` and `gamma` do in an RBF SVM?**

> [!TIP] Answer
> “`C` controls the penalty for violating the margin. Larger values make the model try harder to fit the training points. `gamma` controls how far the influence of an example reaches. Large gamma gives very local influence and can create a wiggly boundary. I usually scale first and start with `gamma="scale"`.”

> [!WARNING]
> **5. How does KNN classify a sample? How do you pick k?**

> [!TIP] Answer
> “I calculate distances from the new sample to the training points and let the closest k vote. k is the number of neighbors, independent of the number of classes. A small k is sensitive to noise and a very large k can smooth away useful patterns. In our practice code, scaled inputs and k = 5 gave a good first result.”

> [!WARNING]
> **6. Why standardize SVM and KNN inputs? What about Random Forest?**

> [!TIP] Answer
> “KNN uses distances, and distance also drives RBF similarity. If one feature is measured in much larger units, it can dominate both. Standardizing puts features on comparable scales. A forest splits features by thresholds, so scaling is generally unnecessary. During CV I fit the scaler inside the pipeline so every fold learns its own statistics.”

> [!WARNING]
> **7. What is PCA, and what does keeping 95% of variance mean?**

> [!TIP] Answer
> “PCA finds orthogonal directions that capture as much variation as possible in the training features. Keeping 95% means retaining enough components to explain at least 95% of that variance. This can remove redundancy and reduce the input size. Low-variance directions can still carry class information, so I check whether accuracy actually improves.”

> [!WARNING]
> **8. What is the difference between LDA and PCA?**

> [!TIP] Answer
> “PCA is unsupervised. It keeps directions of high overall variance without using class labels. Linear Discriminant Analysis uses labels and looks for directions where class means are far apart relative to the variation within each class. For c classes, LDA can produce at most c minus one discriminant components. I fit either transformation on training data before transforming the test set.”

> [!WARNING]
> **9. What are sigmoid and softmax? Where would you use each?**

> [!TIP] Answer
> “Sigmoid maps one logit to a number between zero and one. One sigmoid output can represent the positive class in a binary task. Separate sigmoids also work for multilabel tasks where several labels can be true. Softmax takes all the class logits together and gives probabilities that sum to one. I use that for mutually exclusive classes, like the ten digits.”

> [!WARNING]
> **10. What do learning rate, momentum, batch size and epochs mean in an MLP?**

> [!TIP] Answer
> “The hidden layers learn nonlinear combinations of the features. With SGD, the learning rate sets the size of the weight updates and momentum carries some of the previous update forward. Batch size is how many training examples contribute to one update. An epoch is one pass through the training set, and `max_iter` limits the number of epochs for the stochastic solver.”

> [!WARNING]
> **11. How does Random Forest improve on a single tree?**

> [!TIP] Answer
> “A forest trains many trees, typically on different bootstrap samples of the training data. It also considers a random subset of features for each split, which makes the trees less similar. For classification it combines their class probability estimates and picks the highest. Averaging helps reduce the variance of an individual tree.”

> [!WARNING]
> **12. Why compare four train/test splits? What stayed fair across models?**

> [!TIP] Answer
> “I tried 50:50, 60:40, 70:30 and 80:20 to see how the models respond to different amounts of training data. The models compared on a given split saw the same rows, and stratification kept each class represented. A bigger training set may help the model, while the smaller test set can produce a less stable estimate.”

> [!WARNING]
> **13. What do ROC and AUC measure? Why use scores instead of predicted labels?**

> [!TIP] Answer
> “ROC plots true positive rate against false positive rate as I vary the decision threshold. AUC summarizes how well the scores rank positives above negatives. An AUC of roughly 0.5 means chance-level ranking and 1 means perfect ranking. I use decision scores or probabilities because fixed predicted labels give me only one operating point.”

> [!WARNING]
> **14. How did you make a multiclass ROC curve for Wine and Digits?**

> [!TIP] Answer
> “I put the true labels into one-hot columns in the same order as `model.classes_`, and get one predicted probability per class. For a micro-average ROC, I flatten both arrays and draw one ROC curve from all the class decisions together. A macro AUC instead averages the AUCs of the separate one-vs-rest curves, giving each class equal weight.”

> [!WARNING]
> **15. How do learning and loss curves help you diagnose overfitting?**

> [!TIP] Answer
> “A learning curve plots training and validation scores as the number of training examples increases. High training accuracy with much lower validation accuracy suggests overfitting. If both scores are low and close, the model may be underfitting. The MLP also has a loss curve by optimizer iteration. For an SVM or forest I can compare log loss by training set size when probability estimates are available.”

> [!WARNING]
> **16. How do you choose model settings without overfitting the test set?**

> [!TIP] Answer
> “I start with a reasonable setting, like a standardized RBF SVM with `C=2` and `gamma="scale"`, or KNN with five neighbors. If I compare settings, I use validation data or cross-validation within the training set. Once I choose, I refit on the training data and score the held-out test set. A high score belongs to that dataset and split.”

## Assignment 3 — HMM, CNN and RNN

> [!WARNING]
> **1. What is a Hidden Markov Model? What are its three sets of probabilities?**

> [!TIP] Answer
> “An HMM models observations generated by a sequence of hidden states. The initial probabilities tell me where the sequence can start. The transition matrix gives the chance of the next state given the current state. The emission distribution tells me how likely an observation is in a given state.”

> [!WARNING]
> **2. What is the difference between GaussianHMM and MultinomialHMM?**

> [!TIP] Answer
> “They use the same idea of hidden states and transitions. The difference is what each state can emit. GaussianHMM models continuous numeric vectors with a Gaussian mean and covariance per state. MultinomialHMM expects a vector of nonnegative integer counts. In our experiment each step had one symbol, so we represented it as a one-hot count vector with one trial.”

> [!WARNING]
> **3. How do you turn continuous features into observations for a MultinomialHMM?**

> [!TIP] Answer
> “I learn quantile boundaries on the training set and use them to put each reading into a bin. The report version combines the column index with the bin index, so bin 2 for feature 0 is a different symbol from bin 2 for feature 1. I then one-hot encode that symbol and use the same training boundaries on the test data.”

> [!WARNING]
> **4. How can HMMs solve classification? Are the hidden states the class labels?**

> [!TIP] Answer
> “I fit one HMM on the sequences belonging to each class. When a test sequence arrives, I calculate its log-likelihood under every class model and add the log class prior in the report setup. Then I choose the class with the highest score. Each class model has its own hidden states, so their indices describe internal sequence patterns.”

> [!WARNING]
> **5. Why supply `lengths` to the HMM, and why does feature order matter?**

> [!TIP] Answer
> “The library receives the observations stacked together. Lengths tell it where one sample stops and the next begins, so transitions are estimated within each sequence. The report grouped Ionosphere into 17 radar pairs and breast cancer into three groups of ten measurements for Gaussian emissions. The breast cancer order is a modeling choice for tabular data. Changing it can change the estimated transitions and predictions.”

> [!WARNING]
> **6. What do `n_components`, `covariance_type` and `n_iter` control?**

> [!TIP] Answer
> “`n_components` is the number of hidden states per model. In a Gaussian HMM, diagonal covariance estimates feature variances separately within each state. Tied covariance shares one covariance matrix across states. `n_iter` caps EM training iterations. I use training-side validation to select capacity because a better training likelihood can still generalize worse.”

> [!WARNING]
> **7. How do you compute ROC/AUC for the two HMM classes?**

> [!TIP] Answer
> “I take the class-1 log score minus the class-0 log score. If I am using class priors, both scores already include them. A larger difference means stronger evidence for class 1. Equivalently, I can use the class-1 softmax score for ranking. ROC then sweeps a threshold over that score.”

> [!WARNING]
> **8. What is the difference between the forward algorithm, Viterbi and Baum–Welch?**

> [!TIP] Answer
> “The forward algorithm sums over possible hidden paths to score how likely an observed sequence is. Viterbi finds the single most likely hidden-state path. Baum–Welch is the EM training procedure that estimates the model's transition and emission parameters. For classifying with one HMM per class, I need each model's sequence likelihood.”

> [!WARNING]
> **9. How do you interpret HMM training and learning curves?**

> [!TIP] Answer
> “The EM curve shows how the class model's likelihood changes with iterations, or I can plot the negative log-likelihood per observation as a loss. A plateau tells me training is making little further progress. The learning curve varies the amount of training data and evaluates on a fixed inner validation set. That's what I use to see whether adding data helps prediction.”

> [!WARNING]
> **10. What is a CNN, and what are convolution, pooling and ReLU doing?**

> [!TIP] Answer
> “A CNN applies a small learned filter across different positions of an image. Early filters can learn local patterns like edges. ReLU adds nonlinearity by keeping positive activations and setting negatives to zero. Pooling reduces the feature map size, and the final classifier uses the extracted features to score each class.”

> [!WARNING]
> **11. What is an RNN? How does it read an image, and why use LSTM?**

> [!TIP] Answer
> “An RNN processes a sequence one step at a time while carrying a hidden state forward. For the row-sequence image model, a step is one image row. A 32×32 RGB image becomes 32 steps of 96 pixel values. LSTM uses gates to control what information to keep or forget, which helps it carry useful information across more steps.”

> [!WARNING]
> **12. How do VGG-16, AlexNet and GoogLeNet differ from the compact CNN?**

> [!TIP] Answer
> “VGG-16 stacks many small 3×3 convolutions in blocks. AlexNet uses a staged stack of convolutions and a dense classifier, with its early layers adapted for our small images. GoogLeNet uses Inception blocks, where parallel branches extract patterns at different scales and concatenate the results. The compact CNN uses fewer layers, so it trains more quickly for a lab baseline.”

> [!WARNING]
> **13. Why use softmax and sparse categorical cross-entropy for MNIST?**

> [!TIP] Answer
> “Each image belongs to exactly one digit class, so softmax produces ten scores that sum to one. My labels are integers from zero to nine, which is what sparse categorical cross-entropy expects. The loss gets larger when the model gives the true digit a low probability. For independent yes-or-no labels I would use separate sigmoids with binary cross-entropy.”

> [!WARNING]
> **14. How did you prepare and split MNIST and CIFAR-10?**

> [!TIP] Answer
> “MNIST is grayscale and CIFAR-10 is RGB. In the compact Keras comparison I pad MNIST to 32×32 and repeat its channel to share the RGB input shape. Both sets of pixels are scaled to 0–1. For the assignment split study I pooled and made fresh stratified splits, then took validation rows from training. I report those as custom splits because the official dataset holdouts are a separate benchmark protocol.”

> [!WARNING]
> **15. What do the epoch curves, confusion matrix and ROC tell you for a CNN or RNN?**

> [!TIP] Answer
> “I look at training and validation curves to see whether generalization keeps improving as the network trains. If training loss falls and validation loss rises, I would consider stopping sooner. The confusion matrix shows which classes are mixed up. The one-vs-rest ROC curves tell me how well each class's probability separates that class from the rest, and macro AUC averages those class scores.”

## Assignment 4 — Clustering

> [!WARNING]
> **1. What are the main types of clustering algorithms?**

> [!TIP] Answer
> “I group them by how they define a cluster. Partition methods like K-means and K-medoids assign each point to one of k groups. Hierarchical methods repeatedly merge or split groups and show this in a dendrogram. Density methods like DBSCAN and OPTICS look for connected regions with enough nearby points and can leave isolated points as noise.”

> [!WARNING]
> **2. How does K-means work? What does it minimize?**

> [!TIP] Answer
> “I start with k centroids. I assign each point to its closest centroid, then replace each centroid with the mean of all points assigned to it. I repeat those two steps until the assignments or centers stabilize. The objective is the sum of squared distances from the points to their assigned centroids, also called inertia or within-cluster SSE.”

> [!WARNING]
> **3. What is K-means++? How is it different from ordinary K-means?**

> [!TIP] Answer
> “K-means++ changes only how I pick the initial centers. After the first center, it favors points whose squared distance to their closest existing center is large, so the seeds usually start spread out. The assignment and mean-update steps are the same. If I use multiple initializations, I keep the run with the smallest inertia for that k.”

> [!WARNING]
> **4. How would you choose k, and what is the elbow method?**

> [!TIP] Answer
> “I try a small range of k values and plot the inertia for each. Inertia tends to fall as k increases because the centers can fit smaller groups. The elbow is where adding another cluster stops reducing inertia by much. I can also check silhouette and whether the groups make sense for the problem, especially when the elbow is unclear.”

> [!WARNING]
> **5. What is the full form of DBSCAN, and how does it work?**

> [!TIP] Answer
> “DBSCAN stands for **Density-Based Spatial Clustering of Applications with Noise**. It looks for connected dense regions. A point is a core point if its `eps` neighborhood contains at least `min_samples` points, including itself. Connected core points form a cluster, nearby non-core points can join as border points, and unassigned points get the noise label `-1`.”

> [!WARNING]
> **6. What happens if `eps` or `min_samples` changes?**

> [!TIP] Answer
> “`eps` is the neighborhood radius. If it's too small, many points become noise or split into small groups. If it's too large, separate groups can connect. Increasing `min_samples` makes the density requirement stricter. I scale the input features first, then look at the cluster count and noise fraction along with the scores.”

> [!WARNING]
> **7. When would you choose K-means versus DBSCAN?**

> [!TIP] Answer
> “I use K-means when I can choose k and expect compact groups around centers. It assigns every point, so outliers can pull the centroids. DBSCAN does not require k, can find irregular shapes and can mark outliers as noise. I need to choose a meaningful density radius, and a single radius can struggle if some groups are much denser than others.”

> [!WARNING]
> **8. What is a dendrogram? How does Ward linkage build it?**

> [!TIP] Answer
> “A dendrogram is a tree diagram of hierarchical merges. Agglomerative clustering starts with each point in its own group. Ward linkage merges the pair that causes the smallest increase in within-cluster squared error. The height of each join shows the linkage distance. I cut the tree at a height to turn it into cluster labels, then score those labels.”

> [!WARNING]
> **9. What is the difference between a centroid and a medoid?**

> [!TIP] Answer
> “A centroid is the mean of a group's coordinates and can lie somewhere no observation exists. A medoid is an actual observation chosen to be central, usually by minimizing its total distance to the other members. Our K-medoids implementation updates the medoid within each current group. Classical PAM can also evaluate a swap with any non-medoid across the partition.”

> [!WARNING]
> **10. How do Bisecting K-means and OPTICS differ from their related methods?**

> [!TIP] Answer
> “Bisecting K-means starts with all points in one cluster and repeatedly uses a two-way K-means split until it reaches k clusters. OPTICS is closer to DBSCAN. It orders points using density reachability, so I can examine cluster structure across density levels. The assignment used DBSCAN-style extraction from that ordering.”

> [!WARNING]
> **11. If you were asked for any two clustering performance metrics, which would you explain?**

> [!TIP] Answer
> “I would pick **silhouette** and **Calinski–Harabasz**. Silhouette tells me whether points are closer to their own group than the nearest alternative. CH compares how far apart the group centers are with how spread out the groups are, taking the sample and cluster counts into account. Higher is better for both. If asked for Davies–Bouldin instead, lower is better.”

> [!WARNING]
> **12. What does the silhouette score tell you?**

> [!TIP] Answer
> “For each point, I compare its average distance to its own cluster with the smallest average distance to another cluster. Near +1 means the point fits its group well. Near zero means it sits between groups. A negative value means it is closer on average to another group. The overall silhouette is the mean of those point scores.”

> [!WARNING]
> **13. What does the Calinski–Harabasz index measure?**

> [!TIP] Answer
> “CH compares **between-cluster dispersion** with **within-cluster dispersion**, adjusted for the number of clusters and samples. A higher score means the cluster centers are farther apart relative to the spread inside the clusters. I compare scores on the same features and rows, because changing the scaling or which rows are included can change the result.”

> [!WARNING]
> **14. What does the Davies–Bouldin index measure?**

> [!TIP] Answer
> “For each cluster, Davies–Bouldin finds the other cluster that looks most similar to it based on their within-cluster spread and the distance between their centers. It averages those worst comparisons. Lower is better because it means the groups are tight compared with how far apart their centers are.”

> [!WARNING]
> **15. When can these internal metrics be undefined or misleading?**

> [!TIP] Answer
> “I need at least two scored groups and fewer groups than scored points. If DBSCAN gives me all noise or just one cluster after I remove noise, these indices are undefined for that result. I also state how many points were excluded. A high score calculated on a small non-noise subset tells me about those points only. Metrics based on compactness or centroids can also favor rounder groups.”

> [!WARNING]
> **16. What is the difference between internal and external clustering metrics?**

> [!TIP] Answer
> “Internal scores such as silhouette, CH and Davies–Bouldin use the features and cluster assignments. External scores such as Rand and Adjusted Rand compare the clusters with known labels by looking at pairs of points. Mutual information measures how much the two sets of labels tell me about each other. ARI and adjusted MI account for chance agreement, while normalized MI rescales MI.”

> [!WARNING]
> **17. Why is ordinary accuracy misleading for clustering? What is mapped accuracy?**

> [!TIP] Answer
> “Cluster IDs are arbitrary. Two identical partitions could call the same groups 0 and 1 in opposite orders. To report mapped accuracy, I build the cluster-versus-class count table and find the one-to-one pairing that matches the most rows. The known classes are used after fitting to choose that pairing. ARI already ignores arbitrary label numbers.”

> [!WARNING]
> **18. What do SSE and SSB mean? Why scale features before clustering?**

> [!TIP] Answer
> “SSE measures cohesion by summing squared distances from points to their group means. SSB measures separation by summing the squared distances from group means to the overall mean, weighted by group size. The two sum to the total squared spread when computed on the same rows and partition. I scale features so a large-unit variable does not dominate the distances and squared sums.”
