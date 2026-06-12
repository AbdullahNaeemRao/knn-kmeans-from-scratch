import random

class KMeans:
    def __init__(self, k, dist_type, max_loops):
        self.k = k
        self.dist_type = dist_type
        self.max_loops = max_loops
        self.centers = []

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

    def split_data(self, data, split_text):
        parts = split_text.split("-")
        train_num = int(parts[0])
        percent = train_num / 100
        
        copy_data = []
        for d in data:
            copy_data.append(d)
            
        random.shuffle(copy_data)
        cut_point = int(len(copy_data) * percent)
        
        train_x = copy_data[0:cut_point]
        test_x = copy_data[cut_point:]
        
        return train_x, test_x

    def fit(self, train_x):
        self.centers = random.sample(train_x, self.k)
        
        for loop in range(self.max_loops):
            groups = []
            for i in range(self.k):
                groups.append([])
                
            for point in train_x:
                min_d = 999999
                best_i = 0
                for i in range(self.k):
                    d = self.get_dist(point, self.centers[i])
                    if d < min_d:
                        min_d = d
                        best_i = i
                groups[best_i].append(point)
                
            new_centers = []
            for i in range(self.k):
                if len(groups[i]) > 0:
                    new_c = []
                    num_features = len(train_x[0])
                    for f in range(num_features):
                        f_sum = 0
                        for p in groups[i]:
                            f_sum = f_sum + p[f]
                        new_c.append(f_sum / len(groups[i]))
                    new_centers.append(new_c)
                else:
                    new_centers.append(self.centers[i])
                    
            same = True
            for i in range(self.k):
                for f in range(len(self.centers[i])):
                    if self.centers[i][f] != new_centers[i][f]:
                        same = False
            
            if same == True:
                break
                
            self.centers = new_centers

    def predict(self, test_x):
        ans = []
        for point in test_x:
            min_d = 999999
            best_i = 0
            for i in range(self.k):
                d = self.get_dist(point, self.centers[i])
                if d < min_d:
                    min_d = d
                    best_i = i
            ans.append(best_i)
        return ans

    def silhouette(self, test_x, test_y):
        all_groups = []
        for y in test_y:
            if y not in all_groups:
                all_groups.append(y)
                
        if len(all_groups) < 2 or len(test_x) < 2:
            return 0
            
        total_s = 0
        for i in range(len(test_x)):
            p1 = test_x[i]
            g1 = test_y[i]
            
            same_dists = []
            for j in range(len(test_x)):
                if i != j and test_y[j] == g1:
                    d = self.get_dist(p1, test_x[j])
                    same_dists.append(d)
                    
            a = 0
            if len(same_dists) > 0:
                a = sum(same_dists) / len(same_dists)
                
            b = 999999
            for g2 in all_groups:
                if g1 != g2:
                    other_dists = []
                    for j in range(len(test_x)):
                        if test_y[j] == g2:
                            d = self.get_dist(p1, test_x[j])
                            other_dists.append(d)
                    if len(other_dists) > 0:
                        avg_other = sum(other_dists) / len(other_dists)
                        if avg_other < b:
                            b = avg_other
                            
            max_ab = a
            if b > a:
                max_ab = b
                
            if max_ab > 0:
                score = (b - a) / max_ab
                total_s = total_s + score
                
        return total_s / len(test_x)

x_data = [[1, 2], [1.5, 1.8], [2, 1.5], [8, 8], [8.5, 9], [9, 8.2], [1.2, 1.9], [8.8, 8.5]]

my_kmeans = KMeans(2, "euclidean", 100)
train_x, test_x = my_kmeans.split_data(x_data, "60-40")

my_kmeans.fit(train_x)
preds = my_kmeans.predict(test_x)
score = my_kmeans.silhouette(test_x, preds)

print("Test Data:", test_x)
print("Clusters :", preds)
print("Score    :", score)