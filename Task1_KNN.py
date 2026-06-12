import random

class KNN:
    def __init__(self, k, dist_type, weight_type):
        self.k = k
        self.dist_type = dist_type
        self.weight_type = weight_type
        self.train_x = []
        self.train_y = []

    def get_dist(self, p1, p2):
        total = 0
        for i in range(len(p1)):
            diff = p1[i] - p2[i]
            if self.dist_type == "manhattan":
                total = total + abs(diff)
            else:
                total = total + (diff * diff)
        
        if self.dist_type == "manhattan":
            return total
        else:
            return total ** 0.5

    def split_data(self, x, y, split_text):
        parts = split_text.split("-")
        train_num = int(parts[0])
        percent = train_num / 100
        
        combined = []
        for i in range(len(x)):
            combined.append([x[i], y[i]])
            
        random.shuffle(combined)
        
        cut_point = int(len(combined) * percent)
        
        train_data = combined[0:cut_point]
        test_data = combined[cut_point:]
        
        for item in train_data:
            self.train_x.append(item[0])
            self.train_y.append(item[1])
            
        test_x = []
        test_y = []
        for item in test_data:
            test_x.append(item[0])
            test_y.append(item[1])
            
        return test_x, test_y

    def predict(self, test_x):
        results = []
        for point in test_x:
            all_dists = []
            for i in range(len(self.train_x)):
                d = self.get_dist(point, self.train_x[i])
                label = self.train_y[i]
                all_dists.append([d, label])
                
            all_dists.sort()
            
            top_k = []
            limit = self.k
            if len(all_dists) < limit:
                limit = len(all_dists)
                
            for i in range(limit):
                top_k.append(all_dists[i])
                
            votes = {}
            for item in top_k:
                d = item[0]
                lbl = item[1]
                
                w = 1
                if self.weight_type == "distance":
                    w = 1 / (d + 0.0001)
                    
                if lbl in votes:
                    votes[lbl] = votes[lbl] + w
                else:
                    votes[lbl] = w
                    
            best_lbl = ""
            max_v = -1
            for key in votes:
                if votes[key] > max_v:
                    max_v = votes[key]
                    best_lbl = key
                    
            results.append(best_lbl)
            
        return results

    def show_matrix(self, real_y, pred_y):
        names = []
        for y in real_y:
            if y not in names:
                names.append(y)
        for y in pred_y:
            if y not in names:
                names.append(y)
        names.sort()

        print("\nConfusion Matrix:")
        print("Real \\ Pred", end="  ")
        for n in names:
            print(n, end="  ")
        print()

        for n1 in names:
            print(n1, end="        ")
            for n2 in names:
                count = 0
                for i in range(len(real_y)):
                    if real_y[i] == n1 and pred_y[i] == n2:
                        count = count + 1
                print(count, end="  ")
            print()

x_data = [[5, 25], [6, 26], [30, 60], [35, 65], [5.5, 25.5], [31, 61], [4, 24], [32, 62], [7, 28], [28, 58]]
y_data = ["Cat", "Cat", "Dog", "Dog", "Cat", "Dog", "Cat", "Dog", "Cat", "Dog"]

my_knn = KNN(3, "euclidean", "uniform")
test_x, test_y = my_knn.split_data(x_data, y_data, "70-30")
preds = my_knn.predict(test_x)

print("Real:", test_y)
print("Pred:", preds)
my_knn.show_matrix(test_y, preds)