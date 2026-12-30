
import math

class KNN:

    def __init__(self, k):
        if not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer")

        self.k = k
        self.dtrain = None

    # Fit training data
    def fit(self, dtrain):

        if not dtrain:
            raise ValueError("Training dataset cannot be empty")

        if self.k > len(dtrain):
            raise ValueError("k cannot be greater than training samples")

        self.dtrain = dtrain

    # Prediction method
    def predict(self, xq):

        if self.dtrain is None:
            raise ValueError("Model has not been trained. Call fit() first.")

        dis_list = []

        for point in self.dtrain:

            # Calculate Euclidean distance
            d = math.sqrt(
                sum(
                    (xq[i] - point[i]) ** 2
                    for i in range(len(xq))
                )
            )

            dis_list.append((point, d))

        # Sort according to distance
        dis_list = sorted(dis_list, key=lambda x: x[1])

        # Select K nearest neighbours
        knn_points = dis_list[:self.k]

        pos = 0
        neg = 0

        # Majority voting
        for point in knn_points:

            if point[0][-1] == 1:
                pos += 1
            else:
                neg += 1

        if pos > neg:
            return 1
        elif neg > pos:
            return 0
        else:
            return "Tie"

    # Accuracy calculation
    def accuracy(self, Dtest):

        if not Dtest:
            raise ValueError("Testing dataset cannot be empty")

        count = 0

        for point in Dtest:

            y_predicted = self.predict(point[:-1])

            if y_predicted == point[-1]:
                count += 1

        acc = (count / len(Dtest)) * 100

        return acc


# Creating model
model = KNN(k=3)

# Training dataset
dtrain = [
    (1, 2, 0),
    (2, 3, 0),
    (3, 1, 0),
    (3, 4, 0),
    (5, 5, 1),
    (6, 7, 1),
    (7, 5, 1),
    (8, 8, 1),
    (6, 3, 1),
    (4, 6, 1)
]

# Query point
xq = (4, 4)

# Testing dataset
Dtest = [
    (2, 2, 0),
    (7, 6, 1),
    (4, 4, 1),
    (5, 2, 0),
    (8, 7, 1)
]

# Training
model.fit(dtrain)

# Prediction
res = model.predict(xq)
print("Prediction:", res)

# Accuracy
acc = model.accuracy(Dtest)
print(f"Accuracy: {acc:.2f}%")
