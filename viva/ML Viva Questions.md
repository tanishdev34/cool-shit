---
tags: [ml, viva, questions, revision]
cssclasses: [ml-viva-qa]
---
# ML Viva Questions

Say the short answer first. Use the example to explain it in your own words or to answer a follow-up.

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
> “Naive Bayes asks which class makes the evidence most likely. I start with how common each class is, then combine that with how likely each feature is in that class. The shortcut is to treat the features as independent once I know the class.”
>
> **Example.** Think of a spam filter. If “free” and “prize” both occur often in spam, seeing both pushes the prediction toward spam. The model combines their evidence separately even if the words often appear together.

> [!WARNING]
> **2. What is the difference between Gaussian, Multinomial and Bernoulli Naive Bayes?**

> [!TIP] Answer
> “Gaussian NB is for measurements, Multinomial NB is for counts, and Bernoulli NB is for yes-or-no features.”
>
> **Example.** A flower's petal length of 4.8 cm is a measurement. Seeing “free” three times is a count. Recording only whether “free” appeared gives 1 or 0, which is a Bernoulli feature. Bernoulli can learn from absence too.

> [!WARNING]
> **3. How did you prepare the features for the three variants?**

> [!TIP] Answer
> “I standardized continuous inputs for Gaussian NB. I kept the Multinomial features nonnegative. For Bernoulli, I scaled values to a common range so I could threshold them into zeros and ones.”
>
> **Example.** If a scaled value is 0.8 and the threshold is 0.3, it becomes 1. A value of 0.2 becomes 0. Our Iris run used `binarize=None`, which skips that conversion even though binary inputs are the usual setup.

> [!WARNING]
> **4. What do `alpha` and `var_smoothing` control?**

> [!TIP] Answer
> “Both keep the model from becoming too certain because of limited data. `alpha` helps with events the model rarely sees. `var_smoothing` helps Gaussian NB when the observed values barely vary.”
>
> **Example.** If “coupon” never occurred in the training spam messages, adding a small imaginary count prevents the model from assigning it zero probability. If every training flower in a class had almost the same petal width, smoothing gives the estimated variance a small cushion.

> [!WARNING]
> **5. How does a decision tree choose its next split?**

> [!TIP] Answer
> “A decision tree tries yes-or-no questions and chooses one that makes the resulting groups as pure as possible. A pure group is mostly or entirely one class.”
>
> **Example.** Suppose 5 cats and 5 dogs are mixed together. A split that puts all 5 cats on one side and all 5 dogs on the other is better than a split that leaves cats and dogs mixed on both sides. At a leaf, the tree predicts its most common class.

> [!WARNING]
> **6. What is the difference between Gini and entropy? What is information gain?**

> [!TIP] Answer
> “Gini and entropy both measure how mixed a group is. Both are zero when all the samples belong to one class. Information gain is how much entropy decreases after a split, accounting for the size of each resulting group.”
>
> **Example.** A node with 5 cats and 5 dogs has Gini 0.5 and entropy 1 bit. If a split separates them perfectly, both children have zero impurity and the information gain is 1 bit.

> [!WARNING]
> **7. What do `max_depth`, `min_samples_split`, `min_samples_leaf` and `max_features` do?**

> [!TIP] Answer
> “Depth limits how many questions can be asked in a row. Minimum split size controls whether a group is large enough to split. Minimum leaf size controls how small either resulting group can be. Maximum features controls how many columns the tree can consider at a split.”
>
> **Example.** If `min_samples_leaf=5`, a proposed split into groups of 19 and 1 is rejected. That stops the tree from making a rule just for the one unusual training row.

> [!WARNING]
> **8. When would you choose a decision tree over Naive Bayes? Does a tree need scaling?**

> [!TIP] Answer
> “I choose a tree when I want rules I can read and explain. Naive Bayes is a fast starting point when the features fit one of its variants. Trees usually work on the original feature scale because they make yes-or-no comparisons.”
>
> **Example.** A tree might ask whether petal width is under 1 cm. Converting to millimeters gives the same split at 10 mm. Either rule sends exactly the same flowers down each branch.

> [!WARNING]
> **9. Why split and stratify before fitting a scaler or choosing parameters?**

> [!TIP] Answer
> “I split first so the model learns without seeing the test data. Stratification keeps roughly the same class proportions in both sets. During cross-validation, a pipeline also keeps the scaler from learning from the held-out fold.”
>
> **Example.** If 20% of the data belong to a rare class, a stratified split aims for about 20% in both parts. I calculate the training mean once and use it to transform test values. Including test rows would let them influence the transformation.

> [!WARNING]
> **10. How did you tune the models? What would you do if the lab only asks for fixed settings?**

> [!TIP] Answer
> “I tried several settings on five training folds. I chose the settings with the highest average validation accuracy, trained again on the full training set, and checked the test set at the end. If the lab only asks for fixed settings, I can use a known starting value directly.”
>
> **Example.** For a tree, try depths 2, 4 and 6. If depth 4 performs best across the training folds, fit that depth on all training rows. In our breast cancer example, `max_depth=4` is also a simple fixed Gini setting.

> [!WARNING]
> **11. How do you read a confusion matrix? Which error matters for breast cancer?**

> [!TIP] Answer
> “Rows are actual classes and columns are predicted classes. The diagonal shows correct predictions. For breast cancer, I pay attention to actual malignant cases that were predicted benign.”
>
> **Example.** If the malignant row has 9 under malignant and 1 under benign, the model found 9 out of 10 cases and missed one. I check the label names because scikit-learn gives malignant the numeric label 0 in this dataset.

> [!WARNING]
> **12. Explain accuracy, precision, recall, F1 and weighted averaging.**

> [!TIP] Answer
> “Accuracy means how many total predictions were right. Precision asks how often a positive prediction was right. Recall asks how many of the actual positives were found. F1 balances precision and recall, and a weighted average gives larger classes more influence.”
>
> **Example.** If I flagged 10 cases and 8 were truly positive, precision is 8/10. If 12 cases were actually positive, recall is 8/12. F1 is about 0.73. With 30 correct predictions out of 40 total, accuracy is 0.75.

> [!WARNING]
> **13. What can you read from a decision tree diagram?**

> [!TIP] Answer
> “I follow the tree like a flowchart. At each box I check the feature and threshold, then follow the branch that applies. A leaf shows the predicted class. The sample count and impurity help me see how much data supports that rule.”
>
> **Example.** If the root asks “petal length ≤ 2.5 cm?” and my flower has a 2 cm petal, I take the yes branch. If it goes straight to a leaf labeled Setosa, that's my prediction.

## Assignment 2 — SVM, KNN, MLP and Random Forest

> [!WARNING]
> **1. What does an SVM do, and what are support vectors?**

> [!TIP] Answer
> “An SVM tries to draw a boundary with a wide gap between classes. The points that help pin down the boundary are called support vectors. A soft margin allows a few difficult points to violate the gap.”
>
> **Example.** Imagine dividing red and blue dots on paper with a ruler. The dots closest to the dividing line largely determine where the line can go. Moving a dot far from the line often changes nothing.

> [!WARNING]
> **2. What is a kernel function? Why use the kernel trick?**

> [!TIP] Answer
> “A kernel lets an SVM compare two points as if they had extra features, without constructing those features explicitly. That allows a simple boundary in the new feature space to act like a curved boundary in the original data.”
>
> **Example.** If red dots form a ring around blue dots, a straight line can't divide them. A feature based on distance from the center can separate the inner dots from the ring. This illustrates why a different feature space can help.

> [!WARNING]
> **3. How do linear, polynomial, RBF and sigmoid kernels differ?**

> [!TIP] Answer
> “The linear kernel is the plain dot product. The polynomial kernel can include interactions between features. RBF treats nearby points as more similar. The sigmoid kernel applies an S-shaped function to a scaled dot product.”
>
> **Example.** A straight dividing line might suit linear SVM. A polynomial can capture an effect involving the product of two measurements. RBF is useful when a small patch of points belongs to one class even though points farther away belong to another.

> [!WARNING]
> **4. What do `C` and `gamma` do in an RBF SVM?**

> [!TIP] Answer
> “`C` controls how much the SVM penalizes margin violations. `gamma` controls how far a point's influence reaches in an RBF model. A large gamma makes that influence very local.”
>
> **Example.** One mislabeled dot inside a group might make a high-`C` model work hard to fit it. With high gamma the model can put a tiny island around it. A lower gamma makes each point affect a wider area and usually gives a smoother boundary.

> [!WARNING]
> **5. How does KNN classify a sample? How do you pick k?**

> [!TIP] Answer
> “KNN looks up the k nearest training examples and predicts using their votes. Small k is sensitive to individual noisy points. Bigger k smooths the vote, but it can miss a small local group.”
>
> **Example.** With k = 5, suppose the closest labels are A, A, B, A and B. A wins 3 to 2. With k = 1, the label of one neighbor decides everything.

> [!WARNING]
> **6. Why standardize SVM and KNN inputs? What about Random Forest?**

> [!TIP] Answer
> “I scale SVM and KNN features so differences in units don't dominate distances. A random forest asks threshold questions within individual columns, so it usually doesn't need standardization.”
>
> **Example.** Suppose an income column changes by thousands while an age column changes by tens. Raw distance can be mostly about income. A tree rule such as “age ≤ 30” has the same effect after I convert age in years to months and adjust its threshold.

> [!WARNING]
> **7. What is PCA, and what does keeping 95% of variance mean?**

> [!TIP] Answer
> “PCA combines the original columns into new directions that preserve as much spread in the data as possible. With 95% variance, I keep enough directions to explain at least 95% of the training data's spread.”
>
> **Example.** Imagine points that form a thin diagonal line on a page. One coordinate along the line describes most of their variation. The small sideways variation could still separate the classes, so I check test performance after PCA.

> [!WARNING]
> **8. What is the difference between LDA and PCA?**

> [!TIP] Answer
> “PCA looks for where all points spread out the most, without using class labels. Linear Discriminant Analysis uses the labels to find directions that separate classes relative to how spread out each class is.”
>
> **Example.** Imagine two long horizontal clouds, one above the other. PCA might choose the horizontal direction because most movement is left to right. LDA can choose the vertical direction because that is what separates the two classes.

> [!WARNING]
> **9. What are sigmoid and softmax? Where would you use each?**

> [!TIP] Answer
> “Sigmoid turns a score into a number between 0 and 1. Softmax turns a group of scores into probabilities that add up to 1.”
>
> **Example.** For spam versus not spam, one sigmoid can say the spam probability is 0.8. For one digit out of ten, softmax shares 100% across all ten choices. Separate sigmoids make sense for independent labels, such as a photo that can contain both a cat and a dog.

> [!WARNING]
> **10. What do learning rate, momentum, batch size and epochs mean in an MLP?**

> [!TIP] Answer
> “Learning rate is the size of a weight update. Momentum carries some of the previous update forward. Batch size is how many examples I use for an update. An epoch is one pass through the training examples.”
>
> **Example.** With 100 examples and a batch size of 20, one epoch gives five updates. A huge learning rate can make updates overshoot, like taking steps too big to stop at the bottom of a hill.

> [!WARNING]
> **11. How does Random Forest improve on a single tree?**

> [!TIP] Answer
> “A random forest trains a collection of mostly different trees and combines their predictions. The trees see different samples of the rows and consider different subsets of features, so they are less likely to make the same mistakes.”
>
> **Example.** If four trees are highly confident a row is class A and one favors B, their average prediction will usually favor A. One unusual tree has less influence than if it made the decision alone.

> [!WARNING]
> **12. Why compare four train/test splits? What stayed fair across models?**

> [!TIP] Answer
> “I compared splits with different amounts of training data. Within each split, every model got the same training and test examples. Stratification kept the class mix roughly the same.”
>
> **Example.** With 100 examples, 50:50 gives 50 to train and 50 to test. With 80:20, the model learns from 80, but you'll estimate performance from only 20. One extra mistake then changes accuracy by 5 percentage points.

> [!WARNING]
> **13. What do ROC and AUC measure? Why use scores instead of predicted labels?**

> [!TIP] Answer
> “ROC shows the tradeoff between catching positives and raising false alarms as I change the threshold. AUC summarizes how well the model ranks positives above negatives. AUC around 0.5 is chance-level ranking.”
>
> **Example.** A spam threshold of 0.9 flags fewer messages than a threshold of 0.3, so it may miss more spam but block fewer legitimate emails. The scores let me try all thresholds. The final spam/not-spam labels show only one threshold's behavior.

> [!WARNING]
> **14. How did you make a multiclass ROC curve for Wine and Digits?**

> [!TIP] Answer
> “I compare each class with all the others. For micro ROC, I pool all of those class decisions. For macro AUC, I calculate an AUC per class and average them equally.”
>
> **Example.** If the actual digit is 7, the 7 column is a positive example and the other nine columns are negatives for that image. I match these columns with the model's probabilities in the same class order before pooling them.

> [!WARNING]
> **15. How do learning and loss curves help you diagnose overfitting?**

> [!TIP] Answer
> “A learning curve compares training and validation performance as I give the model more training examples. An MLP loss curve can show how its errors change as the optimizer updates the weights.”
>
> **Example.** If the model gets 99% on training and 78% on validation, it may be memorizing. If both stay around 65%, it may need a better representation or more capacity. With an MLP, falling training loss and rising validation loss is another sign to watch for.

> [!WARNING]
> **16. How do you choose model settings without overfitting the test set?**

> [!TIP] Answer
> “I try settings on validation data or on folds within the training set. Once I've picked a setting, I train again and evaluate on the test set.”
>
> **Example.** If I want to try k = 3, 5 and 7 for KNN, I compare their validation results. Looking at all three test results and reporting only the winner would make the test set part of my selection process.

## Assignment 3 — HMM, CNN and RNN

> [!WARNING]
> **1. What is a Hidden Markov Model? What are its three sets of probabilities?**

> [!TIP] Answer
> “An HMM describes a system where I see clues but can't directly see the state that created them. It has probabilities for the starting state, for moving between states, and for each state producing an observation.”
>
> **Example.** Imagine I can see whether people carry umbrellas but can't see the sky. Rainy and dry are hidden states. Weather changing from one day to the next is a transition. Seeing an umbrella on a rainy day is an emission.

> [!WARNING]
> **2. What is the difference between GaussianHMM and MultinomialHMM?**

> [!TIP] Answer
> “The two HMMs work the same way when they move between hidden states. What differs is the observations they expect. Gaussian HMM expects continuous numbers. Multinomial HMM expects counts of symbols.”
>
> **Example.** A Gaussian state can produce a temperature like 23.6°C. A Multinomial state could emit a count vector like `[0, 1, 0]`, meaning I saw one occurrence of the second symbol and zero of the others.

> [!WARNING]
> **3. How do you turn continuous features into observations for a MultinomialHMM?**

> [!TIP] Answer
> “I use the training data to learn bin boundaries. I turn each continuous number into a bin, give that bin a symbol and convert the symbol to a count vector.”
>
> **Example.** If 0.8 falls in the high bin, and the symbols are low, middle and high, the count vector is `[0, 0, 1]`. The assignment report gives each feature its own set of symbols, so “high for feature A” differs from “high for feature B.”

> [!WARNING]
> **4. How can HMMs solve classification? Are the hidden states the class labels?**

> [!TIP] Answer
> “I train one HMM per class and ask each model how likely the new sequence is. In our report I also adjust for how common each class was in training. I pick whichever class model gives the higher combined score.”
>
> **Example.** If the score is −8 for good radar returns and −13 for bad returns, I predict good. The states inside either model describe patterns within its sequences. A state number like 1 has no fixed class meaning.

> [!WARNING]
> **5. Why supply `lengths` to the HMM, and why does feature order matter?**

> [!TIP] Answer
> “`lengths` tells the library where each sequence ends after I stack them into one array. Feature order matters because an HMM learns what tends to follow what.”
>
> **Example.** If I stack two records that each have three steps, I supply `[3, 3]`. Otherwise the model may learn a transition from the last step of one person to the first step of the next. Reordering the columns within a person also changes the sequence it sees.

> [!WARNING]
> **6. What do `n_components`, `covariance_type` and `n_iter` control?**

> [!TIP] Answer
> “`n_components` is how many hidden states I allow. Diagonal covariance lets each state learn a separate spread for each feature and treats feature correlations as zero within that state. Tied covariance means all states share one covariance matrix. `n_iter` limits the number of training rounds.”
>
> **Example.** A weather model with two states could describe dry and rainy periods. Adding a third state lets it learn another pattern, such as a cloudy period, but it can also fit quirks of the training data.

> [!WARNING]
> **7. How do you compute ROC/AUC for the two HMM classes?**

> [!TIP] Answer
> “I score every sequence with both class models and subtract the class-0 score from the class-1 score. Higher means more evidence for class 1. ROC shows what happens when I change the threshold on that difference.”
>
> **Example.** If class 1 scores −8 and class 0 scores −13, the difference is +5. Another sample with a difference of −2 looks less like class 1. If I already added class priors, I keep them in both scores.

> [!WARNING]
> **8. What is the difference between the forward algorithm, Viterbi and Baum–Welch?**

> [!TIP] Answer
> “Forward answers how likely the clues are overall. Viterbi finds the single most likely sequence of hidden states. Baum–Welch learns the model parameters from observations.”
>
> **Example.** With three days of umbrella sightings, forward adds up the likelihood from all possible weather sequences. Viterbi might return rainy, rainy, dry as the best one. Baum–Welch would use many such sightings to estimate things like how often one rainy day follows another.

> [!WARNING]
> **9. How do you interpret HMM training and learning curves?**

> [!TIP] Answer
> “The training curve shows how well the HMM fits its training sequences as EM runs. The learning curve shows how well it predicts on validation data when I change the amount of training data.”
>
> **Example.** If the negative log-likelihood stops falling after 15 iterations, training has mostly settled. If validation F1 rises from 0.75 to 0.85 when I double the training data, more examples are helping even if every run converges.

> [!WARNING]
> **10. What is a CNN, and what are convolution, pooling and ReLU doing?**

> [!TIP] Answer
> “A CNN slides small learned filters over an image to pick up local patterns. ReLU keeps positive signals and sets negatives to zero. Pooling shrinks the feature map while keeping a summary of what was detected.”
>
> **Example.** A filter can react to a vertical edge wherever it appears. A 2×2 max pool takes the largest response from four neighboring spots, keeping a strong edge signal while making the next layer smaller.

> [!WARNING]
> **11. What is an RNN? How does it read an image, and why use LSTM?**

> [!TIP] Answer
> “An RNN reads one step at a time and carries information forward in a hidden state. In the image version, each step is a row of pixels. An LSTM adds gates so it can keep useful information for longer.”
>
> **Example.** It can see the top curve of a handwritten digit in one row and keep that clue while it reads lower rows. For a 32×32 RGB image there are 32 steps, each with 32 pixels times 3 color values, so 96 values per step.

> [!WARNING]
> **12. How do VGG-16, AlexNet and GoogLeNet differ from the compact CNN?**

> [!TIP] Answer
> “VGG-16 goes deep by stacking many small filters. AlexNet uses several convolution stages followed by dense layers, with the early stages adapted to our small images. GoogLeNet looks at several filter sizes in parallel inside an Inception block. Our compact CNN has fewer layers.”
>
> **Example.** Think of recognizing a face. A small filter can see an edge, and stacked small filters can build bigger shapes from those edges. Inception can look for a fine edge and a larger pattern at the same stage.

> [!WARNING]
> **13. Why use softmax and sparse categorical cross-entropy for MNIST?**

> [!TIP] Answer
> “An MNIST image has one correct digit, so softmax gives ten probabilities that add up to one. Sparse categorical cross-entropy uses the digit's integer label and penalizes the model for giving the true digit a low probability.”
>
> **Example.** For a picture of 7, the target is just the integer `7`. Assigning it probability 0.9 gives a much smaller loss than assigning it 0.1. Sparse means I can pass the integer without making a ten-element one-hot vector.

> [!WARNING]
> **14. How did you prepare and split MNIST and CIFAR-10?**

> [!TIP] Answer
> “MNIST images are grayscale and CIFAR-10 images already have red, green and blue channels. In the compact comparison I give both the same shape and scale the pixel values to 0–1. I keep validation rows separate from both fitting and final testing.”
>
> **Example.** For MNIST I pad 28×28 images to 32×32 and copy the grayscale channel three times. A pixel of 255 becomes 1. The assignment pooled the images and used fresh stratified splits, so those scores refer to the custom holdouts.

> [!WARNING]
> **15. What do the epoch curves, confusion matrix and ROC tell you for a CNN or RNN?**

> [!TIP] Answer
> “I use epoch curves to check the model while it trains, the confusion matrix to see its specific mistakes, and ROC to check how well its scores separate a class from the rest.”
>
> **Example.** If training keeps improving but validation loss rises, I may be overfitting. A confusion matrix might show 5 often mistaken for 3. A one-vs-rest ROC asks how well the model ranks actual 5s above all non-5s.

## Assignment 4 — Clustering

> [!WARNING]
> **1. What are the main types of clustering algorithms?**

> [!TIP] Answer
> “Partition methods such as K-means and K-medoids divide points into groups around centers. Hierarchical methods build a tree of groups. Density methods look for crowded regions and can leave isolated points as noise.”
>
> **Example.** For customers, K-means could give me four groups around four centers. A hierarchy could show two small groups joining into a larger one. DBSCAN could group busy patches on a map and leave a customer far from everyone else unassigned.

> [!WARNING]
> **2. How does K-means work? What does it minimize?**

> [!TIP] Answer
> “I choose k starting centers and put each point with its nearest center. I move each center to the mean of its group and repeat. K-means tries to keep the sum of squared distances to the centers small.”
>
> **Example.** With points 1, 2, 9 and 10, and starting centers 1 and 10, the first groups are {1, 2} and {9, 10}. Updating the means moves the centers to 1.5 and 9.5. Those centers fit the points more closely.

> [!WARNING]
> **3. What is K-means++? How is it different from ordinary K-means?**

> [!TIP] Answer
> “K-means++ is K-means with a different way to start. It takes the first center at random. It then gives a higher chance to points farther from the centers it already chose. After that, assignments and mean updates work the same way.”
>
> **Example.** If one center is 2 and the remaining candidates are 3 and 10, their squared distances from 2 are 1 and 64. The point 10 is much more likely to become the next center, helping the starting centers spread out.

> [!WARNING]
> **4. How would you choose k, and what is the elbow method?**

> [!TIP] Answer
> “I run K-means with several values of k and plot inertia, the total squared distance from points to their assigned centers. I look for the bend where adding another group starts helping much less.”
>
> **Example.** If inertia for k = 1, 2, 3 and 4 is 1000, 550, 280 and 250, I'd pick k = 3. The drop to 3 is large and adding the fourth barely helps. If there's no clear bend, I also check silhouette and whether the groups make sense.

> [!WARNING]
> **5. What is the full form of DBSCAN, and how does it work?**

> [!TIP] Answer
> “DBSCAN stands for **Density-Based Spatial Clustering of Applications with Noise**. It connects nearby points in crowded regions. A core point has enough neighbors inside its radius, counting itself. Border points can join a core point's group. Anything left over is noise, with label `-1`.”
>
> **Example.** Imagine dots marking people standing on a field. With `min_samples=5`, a person with four others inside the chosen radius is a core point. Connected core points form a group. A lone person far away becomes noise.

> [!WARNING]
> **6. What happens if `eps` or `min_samples` changes?**

> [!TIP] Answer
> “`eps` is how far I look around a point. `min_samples` is how many points I need to call that area crowded. Raising `min_samples` makes the density requirement stricter.”
>
> **Example.** On a map, a tiny radius can make everyone look isolated. A very large radius can join two separate crowds into one. With the same radius, raising the minimum from 3 to 8 can turn small crowds into noise.

> [!WARNING]
> **7. When would you choose K-means versus DBSCAN?**

> [!TIP] Answer
> “I use K-means for compact groups when I can choose k. I use DBSCAN for irregular shapes or when I want isolated points to be flagged as noise.”
>
> **Example.** Two round blobs suit K-means. Two curved moons fit DBSCAN better if both have similar density and a clear gap. A point far away still gets assigned somewhere in K-means, but DBSCAN can mark it `-1`.

> [!WARNING]
> **8. What is a dendrogram? How does Ward linkage build it?**

> [!TIP] Answer
> “A dendrogram shows the order in which clusters join. Ward tries every pair at the current step and picks the merge that adds the least squared distance from points to their group means.”
>
> **Example.** Take {1, 3} and {5}. Before the merge their total squared error is 2. After the merge the mean is 3, giving squared error 8, so the merge costs 6 extra. Ward compares that increase against other pairs. Cutting the dendrogram gives the final groups.

> [!WARNING]
> **9. How do K-medoids and PAM work? How does a medoid differ from a centroid?**

> [!TIP] Answer
> “K-medoids forms k groups around actual data points called medoids. Each point goes to its closest medoid. K-means uses an average as the center, which can fall between data points. PAM stands for **Partitioning Around Medoids**. PAM picks starting medoids in its BUILD step. Then it takes the best swap where replacing one medoid with an unselected point lowers the total distance to the nearest medoids. It stops when no single swap helps.”
>
> **Example.** In {0, 1, 2, 5, 6, 11}, start with medoids 2 and 11. The point 6 currently belongs to the group with center 2. Our assignment code can only choose a new center from each current group, so the group {11} keeps 11. PAM can try replacing 11 with 6 anyway and reassign all the points. The total distance to the nearest center drops from 10 to 9.
>
> **How to pick one medoid.** In {1, 3, 9}, using 1 gives total distance 10, using 3 gives 8, and using 9 gives 14. So 3 is the medoid. The mean is about 4.33.
>
> [PAM reference](https://stat.ethz.ch/R-manual/R-devel/library/cluster/html/pam.html)

> [!WARNING]
> **10. How do Bisecting K-means and OPTICS differ from their related methods?**

> [!TIP] Answer
> “Bisecting K-means starts with one large group and repeatedly splits a group in two. OPTICS looks for density structure like DBSCAN and orders points so I can see clusters that form at different density levels.”
>
> **Example.** If I need three groups, bisecting starts with all points, splits into two, then splits one of those groups again. If a map has a crowded city and a more spread-out town, OPTICS shows how densely connected each area is.

> [!WARNING]
> **11. If you were asked for any two clustering performance metrics, which would you explain?**

> [!TIP] Answer
> “I'd choose silhouette and Calinski–Harabasz. Silhouette asks whether a point fits its own group better than the nearest other group. CH asks whether groups are far apart compared with how spread out they are. Higher is better for both.”
>
> **Example.** Two tight groups with a big gap will usually do better on both than overlapping groups. If asked for Davies–Bouldin instead, I would look for a smaller value.

> [!WARNING]
> **12. What does the silhouette score tell you?**

> [!TIP] Answer
> “Silhouette checks how well each point fits its assigned cluster. Near +1 means it fits well, near 0 means it is near a boundary, and a negative value means another cluster is closer on average.”
>
> **Example.** If my average distance to my own group is 2 and the nearest other group is 8 away on average, the score is `(8 − 2) / 8 = 0.75`. The reported silhouette score averages this over all points.

> [!WARNING]
> **13. What does the Calinski–Harabasz index measure?**

> [!TIP] Answer
> “Calinski–Harabasz, or CH, compares the spread between groups with the spread within groups. Higher is better. It also adjusts for how many groups and points there are.”
>
> **Example.** Suppose two groups each cover a small patch of the map. Moving the patches farther apart while keeping each patch the same size makes their CH score go up. I compare runs on the same scaled data and scored rows.

> [!WARNING]
> **14. What does the Davies–Bouldin index measure?**

> [!TIP] Answer
> “Davies–Bouldin, or DB, checks each group's hardest neighbor. A group is harder to distinguish from its neighbor if both are wide or their centers are close. The score averages those hardest comparisons, so lower is better.”
>
> **Example.** Two small, far-apart groups are easy to tell apart and give a lower DB score. Two wide, overlapping groups are harder to tell apart and give a higher one.

> [!WARNING]
> **15. When can these internal metrics be undefined or misleading?**

> [!TIP] Answer
> “These scores need at least two groups and fewer groups than points. For DBSCAN I say whether I included or removed noise and how many points I actually scored.”
>
> **Example.** If DBSCAN leaves one cluster after I remove noise, silhouette is undefined. If it leaves only 10 of 100 points in two tiny, clear groups, a high score describes those 10 points. It tells me little about the other 90.

> [!WARNING]
> **16. What is the difference between internal and external clustering metrics?**

> [!TIP] Answer
> “Internal metrics use the data and the groups I found. External metrics compare my groups with a known set of labels. Rand scores look at pairs of points, and adjusted Rand accounts for agreement expected by chance.”
>
> **Example.** I can calculate silhouette even without knowing the species of the flowers. If I do know the species, ARI asks whether pairs that share a species tend to end up in the same cluster. Mutual information measures how much knowing the cluster tells me about the original label. Adjusted MI accounts for chance, while normalized MI puts the score on a common scale.

> [!WARNING]
> **17. Why is ordinary accuracy misleading for clustering? What is mapped accuracy?**

> [!TIP] Answer
> “Cluster numbers are just names. If I calculate ordinary accuracy, the names alone can make a perfect grouping look wrong. Mapped accuracy matches each cluster to a class so the total number of correct matches is as large as possible.”
>
> **Example.** Suppose all red points are in cluster 1 and all blue points are in cluster 0. The true labels happen to use 0 for red and 1 for blue. Raw accuracy is zero, but after matching the two labels correctly it's 100%. ARI already treats those two partitions as identical.

> [!WARNING]
> **18. What do SSE and SSB mean? Why scale features before clustering?**

> [!TIP] Answer
> “SSE measures how spread out points are inside their groups. SSB measures how much the group centers differ from the overall center, weighted by each group's size. I scale features so bigger units don't dominate those distances.”
>
> **Example.** For {1, 3} and {9, 11}, the means are 2 and 10. The error inside both groups totals 4, so SSE is 4. The overall mean is 6. The two groups are each 4 away from 6 and each have two points, so SSB is 64.
