# Assignment 6 - Implementation of the SMO Algorithm for Hard-Margin SVM


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import copy
import time

from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

seed = 42

# Kernel 1 = K1: the dot product of X dot Z
def kernel1(X, Z):
  return np.dot(X,Z.T) # need the transpose so it is (n, m) x (m, n)

# Kernel 2 = K2: (K1 + 1) squared
def kernel2(X,Z):
  return (kernel1(X,Z)+1)**2

def hard_margin(kernel, alpha, y):
  return np.sum(alpha) - (0.5 * ((alpha * y) @ kernel @ (alpha * y)))



def SMO(X, y, kernel, eps=1e-8, tau=1e-3, T=10e4, seed=42):
  # SMO Part 1 initialize alpha, gram matrix Kij and
  
  #Gram matrix initialization
  K = kernel(X,X)

  m = X.shape[0]
  rng = np.random.default_rng(seed)
  ui = rng.uniform(0,1,size=m)

  a = np.zeros(m)

  a[y==1] = (ui[y==1] / np.sum(ui[y==1])) # set ai for positive
  a[y==-1] = (ui[y==-1] / np.sum(ui[y==-1])) # set ai for negative

  print("Is sum of y time a 0?", np.isclose(np.sum(a*y), 0.0, atol=eps)) # testing to check if a was computed right using epsilon as threshold

  b = 0

  iteration_history = []


  for i in range(int(T)):
    fxi = K @ (a * y) + b

    Ei = fxi - y # get the E(i) from Part 3

    yifxi = y * fxi
    yifxi = np.asarray(yifxi)
    
    # KKT(i) TODO

    # KKT violators
    vi = np.zeros_like(a)

    #vi[a>0] = yifxi - 1
    #vi[a<0] = np.maximum(0, 1 - yifxi[a<0])
    vi[a > 0] = np.abs(yifxi[a > 0] - 1)
    vi[a == 0] = np.maximum(0, 1 - yifxi[a == 0])
    
    i1 = np.argmax(vi) # 4a get the worst KKT violator index

    if vi[i1] < tau: # use the index to check if Step 3 succeeds
      print(f"Converged - reached KKT tolerance with vi[i1] = {vi[i1]}")
      break

    ei = Ei[i1] - Ei # get e(i) part 4b

    k = K[i1,i1] + np.diag(K) - 2 * K[i1, :] #K[i1,i1] + diagnols of K to get K_ii - 2 * K[i1,i]
    
    valid_k_values = np.where(k > 1e-12)[0]
    valid_k_values = valid_k_values[valid_k_values != i1]

    if len(valid_k_values) == 0:
          print("No valid i for which k = K[i1,i1] + diagnols of K to get K_ii - 2 * K[i1,i]")
          break

    sorted_k = valid_k_values[np.argsort(np.abs(Ei[i1] - Ei[valid_k_values]))[::-1]] # sort numpy array of k indexes based on highest to lowest Ei[k] value

    for index, i2 in enumerate(sorted_k):
      #e = Ei[i2] # get e for current i2 value
      e = Ei[i1] - Ei[i2]
      k = K[i1, i1] + K[i2, i2] - 2 * K[i1, i2] # update k to be 4d
      a_i1_old = a[i1]
      a_i2_old = a[i2]
      a_i2_unc = a_i2_old + y[i2] * e / k
      if y[i1] != y[i2]:
          l = max(0, a_i2_old - a_i1_old)
          h = np.inf
      else:
          l = 0
          h = a_i2_old + a_i1_old

      a_i2_new = np.clip(a_i2_unc, l, h)
      # then to update alpha1 while keeping the equality constraint
      a_i1_new = a_i1_old + y[i1] * y[i2] * (a_i2_old - a_i2_new)
    
      if abs(a_i2_new - a_i2_old) < eps: # skip updates that are too small
          continue

      if a_i1_new < -eps:
          continue

      # to save the updated alpha values
      a[i1] = a_i1_new
      a[i2] = a_i2_new

      # setting tiny alpha values to zero
      a[a < eps] = 0
      # update bias in step 8
      sv = np.where(a > eps)[0]
      b_values = []

      for s in sv:
        ayK = 0.0
        for j in range(len(a)):
          ayK += a[j] * y[j] * K[j,s]
        b_values.append(y[s] - ayK)

      if (len(b_values) > 0):
        b = np.mean(b_values)

      break
            

    # record the objective and training progress
    fxi = K @ (a * y) + b
    predictions = np.where(fxi >= 0, 1, -1)

    objective = hard_margin(K, a, y)
    train_errors = np.sum(predictions != y)

    iteration_history.append({
        "iteration": i + 1,
        "objective": objective,
        "train_errors": int(train_errors),
        "support_vectors": int(np.sum(a > eps)),
        "equality": float(np.sum(a * y)),
        "min_alpha": float(np.min(a)),
        "max_alpha": float(np.max(a))
    })

  #return the trained model and history
  print("iterations:", len(iteration_history))
  print("support vectors:", np.sum(a > eps))
  print("sum(y * alpha):", np.sum(a * y))
  print("min(alpha):", np.min(a))

  return a, b, iteration_history

def getGrid(Xtr):
  # get the max and min for the x value (1st column in each csv)
    xmin = Xtr[:,0].min() - 1 # - 1 for the margin
    xmax = Xtr[:,0].max() + 1 # + 1 for the margin
  
    # get the max and min for the y value (2nd column in each csv)
    ymin = Xtr[:,1].min() - 1 # - 1 for the margin
    ymax = Xtr[:,1].max() + 1 # + 1 for the margin
  
    # create grid from margins
    xrange = np.linspace(xmin, xmax, 300) # create 300 points between xmin and xmax
    yrange = np.linspace(ymin, ymax, 300) # create 300 points between ymin and ymax
  
    xx, yy = np.meshgrid(xrange, yrange) # this will be used for the contour
  
    grid = np.c_[xx.ravel(), yy.ravel()] # flatten the 2D into x,y values so we can use this for our decision function

    return xx, yy, grid

def getDecisionFunction(grid, Xtr, Ytr, kernel, alpha, bias):

  # get the decision matrix over the grid
  decision_function = []
  for g in grid: 
    fx = 0.0
    for index, x in enumerate(Xtr):
      fx += alpha[index] * Ytr[index] * kernel(x,g) # iterate through all Xtr values and append to the fx 
    fx += bias # add the bias after taking the sum of all the product values based on index and x for decision function
    decision_function.append(fx) # add decision function values to match the grid size

  return np.asarray(decision_function)

def getConfusionMatrixAndMargin(Xtr,Ytr,Xte,Yte, kernel, alpha, bias):

  # get decision function over Xtr

  Xtr_fx = getDecisionFunction(Xtr,Xtr,Ytr,kernel,alpha,bias)

  Ytr_predictions = []
  for x in Xtr_fx:
    if x >= 0:
      Ytr_predictions.append(1) # predict 1 if decision function at x is >= 0 based on decision boundary in b1
    else:
      Ytr_predictions.append(-1) # predict -1 otherwise

  # Repeat for Xte
  Xte_fx = getDecisionFunction(Xte,Xtr,Ytr,kernel,alpha,bias)

  Yte_predictions = []
  for x in Xte_fx:
    if x >= 0:
      Yte_predictions.append(1) # predict 1 if decision function at x is >= 0 based on decision boundary in b1
    else:
      Yte_predictions.append(-1) # predict -1 otherwise

  Xtr_confusion = confusion_matrix(Ytr, Ytr_predictions, labels=[-1,1])
  Xte_confusion = confusion_matrix(Yte, Yte_predictions, labels=[-1,1])

  print("\nTrain Confusion Matrix")
  print(Xtr_confusion)

  print("\nTest Confusion Matrix")
  print(Xte_confusion)

  print("\nTraining Accuracy = ", accuracy_score(Ytr,Ytr_predictions)*100)
  print("Test Accuracy = ", accuracy_score(Yte, Yte_predictions)*100)

  # first get ||w||^2

  w2 = 0.0
  
  for i, xi in enumerate(Xtr):
     for j, xj in enumerate(Xtr):
        w2 += alpha[i] * alpha[j] * Ytr[i] * Ytr[j] * kernel(xi,xj)

  w = np.sqrt(w2)

  margin = 2/w
  sum_a = np.sum(alpha)

  print(f"Margin 2/||w|| = {margin}")
  print(f"||w||^2 = {w2}")
  print(f"sum of alpha = {sum_a}")
  print(f"w2 agrees with alpha sum? {np.isclose(w2,sum_a, atol=1e-3)}") # use isclose with the tolerance being tau to check agreement
        

def plotWaAndMisclass(history, pltTitle, supTitle):
  #plot history W(alpha) and misclassifications
  iterations = [h["iteration"] for h in history]
  Walpha = [h["objective"] for h in history]
  misclassifications = [h["train_errors"] for h in history]

  fig, (ax1, ax2) = plt.subplots(1,2)
  ax1.plot(iterations,Walpha, label="W(alpha)")
  ax1.set_xlabel("# of Iterations")
  ax1.set_ylabel("Objective W(alpha)")
  ax1.set_title("W(alpha) vs Iterations")

  ax2.plot(iterations,misclassifications, label="Misclassification")
  ax2.set_xlabel("# of Iterations")
  ax2.set_ylabel("Misclassifications")
  ax2.set_title("Misclassifications vs Iterations")
  fig.suptitle(supTitle)
  plt.savefig(pltTitle)
  plt.show()

def standardize_features(Xtr, Xte):
  mean = np.mean(Xtr, axis=0)
  std = np.std(Xtr, axis=0)

  std[std==0] = 1

  standardized_Xtr = (Xtr - mean) / std
  standardized_Xte = (Xte - mean) / std

  return standardized_Xtr, standardized_Xte


### MLP IMPLEMENTATION PROBLEM 1

sigmoid = lambda z: 1.0 / (1.0 + np.exp(-z))

def mlp_train(X, y, H, eta=0.3, alpha=0.3, epochs=1000, seed = 42):

  epoch_history = []

  rng = np.random.default_rng(seed)

  y_targets = np.where(y==1,0.9,0.1) # fix labels this is what will be used for the rest of training

  w_h = rng.uniform(-0.5, 0.5, (H,X.shape[1]+1)) # initialize hidden weight uniform include bias
  w_o = rng.uniform(-0.5,0.5, H + 1) # initialie output weight uniform include bias (+1)

  dW1p = np.zeros_like(w_h) 
  dW2p = np.zeros_like(w_o)


  examples = X.shape[0]

  for e in range(epochs):
    shuffled_examples = rng.permutation(examples)
    # Backprop from lecture slide
    for i in shuffled_examples:
      x = X[i]                                      # get x from shuffled index
      t = y_targets[i]                              # get t from y_targets and shuffled index

      xa = np.r_[1.0,x]
      h = sigmoid(w_h @ xa)
      ha = np.r_[1.0,h]
      o = sigmoid(w_o @ ha)
      
      d_o = o * (1 - o) * (t - o)                   #output delta
      d_h = h * (1 - h) * (w_o[1:] * d_o)      #hidden delta

      dW2 = eta * np.outer(d_o, ha) + alpha * dW2p  #momentum term
      dW2 = np.asarray(dW2).reshape(-1)
      dW1 = eta * np.outer(d_h, xa) + alpha * dW1p

      w_o += dW2
      w_h += dW1

      dW1p = dW1
      dW2p = dW2

    # Get predictions from forward pass

    # include bias for X to do dot product against w_h and w_o
    pred, _, _, _ = mlp_forward(X, w_h, w_o)

    sse = np.sum((y_targets - pred) **2)        # sse from 

    preds_output = np.where(pred > 0.5, 1, -1)

    errors = np.mean(preds_output != y)

    w_o_copy = copy.deepcopy(w_o)
    w_h_copy = copy.deepcopy(w_h)

    epoch_history.append({
      "epoch": e,
      "sse": sse,
      "error": errors,
      "hidden": w_h_copy,
      "output": w_o_copy
    })

  final_weights = {
    "hidden":w_h,
    "output":w_o
  }
    
  return final_weights, epoch_history

def mlp_train_overfitting_early_stopping(Xtr,Xval,Ytr,Yval, H, eta=0.3,alpha=0.3,epochs=3000,seed=42):
  epoch_history = []
  best_weights = {}
  
  rng = np.random.default_rng(seed)

  ytr_targets = np.where(Ytr==1,0.9,0.1) # fix labels this is what will be used for the rest of training
  yval_targets = np.where(Yval==1,0.9,0.1)

  w_h = rng.uniform(-0.5, 0.5, (H,Xtr.shape[1]+1)) # initialize hidden weight uniform include bias
  w_o = rng.uniform(-0.5,0.5, H + 1) # initialie output weight uniform include bias (+1)

  dW1p = np.zeros_like(w_h) 
  dW2p = np.zeros_like(w_o)


  examples = Xtr.shape[0]
  best_val_score = 1e10
  best_epoch = 0

  for e in range(epochs):
    shuffled_examples = rng.permutation(examples)
    # Backprop from lecture slide
    for i in shuffled_examples:
      x = Xtr[i]                                      # get x from shuffled index
      t = ytr_targets[i]                              # get t from y_targets and shuffled index

      xa = np.r_[1.0,x]
      h = sigmoid(w_h @ xa)
      ha = np.r_[1.0,h]
      o = sigmoid(w_o @ ha)
      
      d_o = o * (1 - o) * (t - o)                   #output delta
      d_h = h * (1 - h) * (w_o[1:] * d_o)      #hidden delta

      dW2 = eta * np.outer(d_o, ha) + alpha * dW2p  #momentum term
      dW2 = np.asarray(dW2).reshape(-1)
      dW1 = eta * np.outer(d_h, xa) + alpha * dW1p

      w_o += dW2
      w_h += dW1

      dW1p = dW1
      dW2p = dW2

    # Get predictions from forward pass

    # include bias for X to do dot product against w_h and w_o
    Xtr_pred, _, _, _ = mlp_forward(Xtr, w_h, w_o)
    Xval_pred, _, _, _ = mlp_forward(Xval,w_h,w_o)

    Xtr_sse = np.sum((ytr_targets - Xtr_pred) **2)        
    Xval_sse = np.sum((yval_targets - Xval_pred) **2)        

    if(Xval_sse < best_val_score):
      best_val_score = Xval_sse
      best_epoch = e + 1
      best_weights = {
        "hidden": w_h,
        "output": w_o
      }
    preds_output = np.where(Xtr_pred > 0.5, 1, -1)

    errors = np.mean(preds_output != Ytr)

    w_o_copy = copy.deepcopy(w_o)
    w_h_copy = copy.deepcopy(w_h)

    epoch_history.append({
      "epoch": e,
      "Xtr_sse": Xtr_sse,
      "Xval_sse": Xval_sse,
      "error": errors,
      "hidden": w_h_copy,
      "output": w_o_copy
    })

  final_weights = {
    "hidden":w_h,
    "output":w_o
  }
    
  return final_weights, epoch_history, best_epoch, best_weights

def mlp_forward(X, w_h, w_o):
  if X.ndim == 1:
    X = X.reshape(1,-1) # allow for list to column_stack
  xa = np.column_stack((np.ones(len(X)),X))
  h = sigmoid(xa @ w_h.T)
  ha = np.column_stack((np.ones(len(h)),h))
  o = sigmoid(ha @ w_o.T)

  return o, h, xa, ha


def gradient(X, y, w_h, w_o, eps=1e-5):

  w_o_gradient = np.zeros_like(w_o)
  w_h_gradient = np.zeros_like(w_h)

  # get deltas copied from mlp_train

  o, h, _, _ = mlp_forward(X,w_h,w_o)
  
  d_o = o * (1 - o) * (t - o)                   #output delta
  d_h = h * (1 - h) * (w_o[1:] * d_o)      #hidden delta

  for i in range(w_o.shape[0]):
    o = w_o[i]
    w_o[i] = o + eps
    positive_eps_o, _, _, ha = mlp_forward(X,w_h,w_o)
    positive_loss = 0.5 * (y - positive_eps_o) **2

    w_o[i] = o - eps
    negative_eps_o, _, _, ha = mlp_forward(X,w_h,w_o)
    negative_loss = 0.5 * (y - negative_eps_o) **2
    w_o[i] = o

    w_o_gradient[i] = np.asarray((positive_loss - negative_loss) / (2 * eps)).item()

  output_grad = -d_o * ha

  for i in range(w_h.shape[0]):
    for j in range(w_h.shape[1]):
      o = w_h[i,j]
      w_h[i,j] = o + eps
      positive_eps_o, _, xa, _ = mlp_forward(X,w_h,w_o)
      positive_loss = 0.5 * ((y - positive_eps_o) **2)

      w_h[i,j] = o - eps
      negative_eps_o, _, xa, _ = mlp_forward(X,w_h,w_o)
      negative_loss = 0.5 * ((y - negative_eps_o) **2)
      w_h[i,j] = o

      w_h_gradient[i,j] = np.asarray((positive_loss - negative_loss) / (2 * eps)).item()

  hidden_grad = -np.outer(d_h,xa)


  relative_difference_w_o = np.abs(output_grad - w_o_gradient) / np.maximum(np.maximum(np.abs(output_grad), np.abs(w_o_gradient)), 1e-12)
  relative_difference_w_h = np.abs(hidden_grad - w_h_gradient) / np.maximum(np.maximum(np.abs(hidden_grad), np.abs(w_h_gradient)), 1e-12)

  print("\nGradient Comparison:")
  print(f"Largest relative difference = {max(np.max(relative_difference_w_o), np.max(relative_difference_w_h))}")


if __name__ == "__main__":
  # get the datasets
  # fixing the dataset used:
  # Iris_Setosa_Versicolor train and test
  df = pd.read_csv("SMO_data/iris_setosa_versicolor_train.csv")
  Xtr_ISV = df.drop(columns=["y"]).to_numpy(dtype=float)
  Ytr_ISV = df["y"].to_numpy(dtype=float)

  df = pd.read_csv("SMO_data/iris_setosa_versicolor_test.csv")
  Xte_ISV = df.drop(columns=["y"]).to_numpy(dtype=float)
  Yte_ISV = df["y"].to_numpy(dtype=float)

  Xtr_ISV_stan, Xte_ISV_stan = standardize_features(Xtr_ISV, Xte_ISV)

  # XOR train and test
  df = pd.read_csv("SMO_data/xor_train.csv")
  Xtr_XOR = df.drop(columns=["y"]).to_numpy(dtype=float)
  Ytr_XOR = df["y"].to_numpy(dtype=float)

  df = pd.read_csv("SMO_data/xor_test.csv")
  Xte_XOR = df.drop(columns=["y"]).to_numpy(dtype=float)
  Yte_XOR = df["y"].to_numpy(dtype=float)

  Xtr_XOR_stan, Xte_XOR_stan = standardize_features(Xtr_XOR, Xte_XOR)

  df = pd.read_csv("SMO_data/rings_train.csv")
  Xtr_R = df.drop(columns=["y"]).to_numpy(dtype=float)
  Ytr_R = df["y"].to_numpy(dtype=float)

  df = pd.read_csv("SMO_data/rings_test.csv")
  Xte_R = df.drop(columns=["y"]).to_numpy(dtype=float)
  Yte_R = df["y"].to_numpy(dtype=float)

  Xtr_R_stan, Xte_R_stan = standardize_features(Xtr_R, Xte_R)

  # iris versicolor vs virginica
  df = pd.read_csv("SMO_data/iris_versicolor_virginica.csv")
  X_tr_IVV = df.drop(columns=["y"]).to_numpy(dtype=float)
  Y_tr_IVV = df["y"].to_numpy(dtype=float)

  # standardize the dataset
  IVV_mean = np.mean(X_tr_IVV, axis=0)
  IVV_std = np.std(X_tr_IVV, axis=0)
  IVV_std[IVV_std == 0] = 1

  X_tr_IVV_stan = (X_tr_IVV - IVV_mean) / IVV_std



  # Problem 1a. 1
  # Initialize hidden weights and output weights
  w_h = np.array([[0.1,0.4,-0.2],[-0.3,0.2,0.5]])
  w_o = np.array([0.2,0.6,-0.4])
  x = np.asarray([1.0, 0])
  t = np.asarray([1.0])
  eta = 0.5
  alpha = 0.0

  dW1p = np.zeros_like(w_h)
  dW2p = np.zeros_like(w_o)

  xa = np.r_[1.0,x]
  h = sigmoid(w_h @ xa)
  ha = np.r_[1.0,h]
  o = sigmoid(w_o @ ha)
  d_o = o * (1 - o) * (t - o)                   #output delta
  d_h = h * (1 - h) * (w_o[1:] * d_o)      #hidden delta

  print(f"o before weight update = {o}")

  dW2 = eta * np.outer(d_o, ha) + alpha * dW2p  #momentum term
  dW1 = eta * np.outer(d_h, xa) + alpha * dW1p

  print(dW2)
  print(dW1)

  w_o += dW2[0]
  w_h += dW1

  dW1p = dW1
  dW2p = dW2[0]
  
  xa = np.r_[1.0,x]
  h = sigmoid(w_h @ xa)
  ha = np.r_[1.0,h]
  o = sigmoid(w_o @ ha)

  print(f"o after weight update = {o}")

  # Problem 1a. 2

  # w_h = np.array([[0.1,0.4,-0.2],[-0.3,0.2,0.5]])
  # w_o = np.array([0.2,0.6,-0.4])
  # x = np.asarray([1.0, 0])
  # t = np.asarray([1.0])
  # eta = 0.5
  # alpha = 0.0

  # gradient(x,t,w_h,w_o)


  # # Problem 1b. 1 - H = 2, 4, 8, 16

  h_vals = [2,4,8,16]
  times = []
  for h in h_vals:
    print(f"\nH = {h}")
    start_time = time.perf_counter()
    weights, history = mlp_train(Xtr_XOR_stan, Ytr_XOR, h) # eta = 0.3, alpha = 0.3 epochs =1000 as default
    end_time = time.perf_counter()
    times.append(end_time-start_time)
    misclass_Xte = []
    misclass_Xtr = []
    for x in range(len(history)):
      errors = history[x]["error"]
      misclass_Xtr.append(errors)
      w_o = history[x]["output"]
      w_h = history[x]["hidden"]
      pred_Xtr, _, _, _ = mlp_forward(Xtr_XOR_stan,w_h,w_o)
          
      pred_Xte, _, _, _ = mlp_forward(Xte_XOR_stan,w_h,w_o)
      preds_output = np.where(np.asarray(pred_Xte) > 0.5, 1, -1)
      errors = np.mean(preds_output != Yte_XOR)
      misclass_Xte.append(errors)

    print(f"\nAverage Training Time across all H values = {np.mean(times)}")

    # call final weights to get confusion matrix for test and train
    w_o, w_h = weights["output"], weights["hidden"]
    pred_Xtr, _, _, _ = mlp_forward(Xtr_XOR_stan,w_h,w_o)      
    pred_Xte, _, _, _ = mlp_forward(Xte_XOR_stan,w_h,w_o)

    pred_Ytr = np.where(np.asarray(pred_Xtr) > 0.5, 1, -1)
    pred_Yte = np.where(np.asarray(pred_Xte) > 0.5, 1, -1)

    Xtr_confusion = confusion_matrix(Ytr_XOR, pred_Ytr, labels=[-1, 1])
    Xte_confusion = confusion_matrix(Yte_XOR, pred_Yte, labels=[-1, 1])

    print("\nTrain Confusion Matrix")
    print(Xtr_confusion)

    print("\nTest Confusion Matrix")
    print(Xte_confusion)

    plt.figure(figsize=(10, 5))
    plt.plot(misclass_Xtr, label='Train Misclassifications')
    plt.plot(misclass_Xte, label='Test Misclassifications')
    plt.xlabel('Epoch')
    plt.ylabel('Misclassifications')
    plt.title('Train vs Test Misclassifactions')
    plt.legend()
    plt.grid()
    plt.savefig(f"Train_vs_Test_H={h}.png")
    plt.close() 

  # Problem 1b. 2 - repeat H with different seeds

  seeds = 5
  for seed in range(seeds):
    weights, history = mlp_train(Xtr_XOR_stan, Ytr_XOR, 2, 0.3, 0.3, 1000,seed=seed)
    w_o, w_h = weights["output"], weights["hidden"]
    pred_Xte, _, _, _ = mlp_forward(Xte_XOR_stan,w_h,w_o)
    preds = np.where(np.asarray(pred_Xte) > 0.5, 1, -1)
    misclass = np.mean(preds != Yte_XOR)
    print(f"Random seed = {seed} Accuracy = {(1-misclass)*100}") 

  # Problem 1b. 3 
  Xtr_D4, Xte, Ytr_D4, Yte = train_test_split(X_tr_IVV_stan,Y_tr_IVV,test_size=0.2, random_state=42, stratify=Y_tr_IVV)

  Xval_D4, Xte_D4, Yval_D4, Yte_D4 = train_test_split(Xte,Yte,test_size=0.5, random_state=42, stratify=Yte) #split the test and validation 50/50 of the 20% from IVV Dataset

  weights, history, best_epoch, best_weights = mlp_train_overfitting_early_stopping(Xtr_D4,Xval_D4,Ytr_D4,Yval_D4,16)

  print(f"\nBest Epoch with Lowest Validation SSE = {best_epoch}")

  w_o, w_h = weights["output"], weights["hidden"]
  pred_final_weight, _, _, _ = mlp_forward(Xte_D4,w_h,w_o)
  pred_best_weight, _, _, _ = mlp_forward(Xte_D4, best_weights["hidden"], best_weights["output"])
  p_b_w = np.where(np.asarray(pred_best_weight) > 0.5, 1, -1)
  p_f_w = np.where(np.asarray(pred_final_weight) > 0.5, 1, -1)
  best_weights_confusion = confusion_matrix(Yte_D4, p_b_w, labels=[-1, 1])
  final_weight_confusion = confusion_matrix(Yte_D4, p_f_w, labels=[-1, 1])

  best_weights_errors = np.mean(p_b_w != Yte_D4)
  final_weights_errors = np.mean(p_f_w != Yte_D4)

  print("Final Weight Confusion:")
  print(final_weight_confusion)
  print(f"Final Weight Accuracy = {(1 - final_weights_errors)*100}\n")
  print("Best Weight Confusion:")
  print(best_weights_confusion)
  print(f"Best Weight Accuracy = {(1 - best_weights_errors)*100}")

  Xtr_sse = []
  Xval_sse = []
  for x in range(len(history)):
    Xtr_sse.append(history[x]["Xtr_sse"])
    Xval_sse.append(history[x]["Xval_sse"])

  plt.figure(figsize=(10,8))
  plt.plot(np.arange(1,3001),Xtr_sse, label="Train SSE")
  plt.plot(np.arange(1,3001),Xval_sse, label="Val SSE")
  plt.axvline(best_epoch,color="red",linestyle="--",label="Lowest Val Error")
  plt.xlabel("Epoch")
  plt.ylabel("SSE")
  plt.title("H=16 Train vs Val SSE")
  plt.legend()
  plt.grid()
  plt.savefig("IVV_Train_Val_SSE.png")

  # Problem 2




  # Problem 3c.

  rng = np.random.default_rng(42)

  Xtr_noise = rng.uniform(-1,1,size=(len(Xtr_R),8))
  Xte_noise = rng.uniform(-1,1,size=(len(Xte_R),8))

  Xtr = np.column_stack((Xtr_noise,Xtr_R))
  Xte = np.column_stack((Xte_noise,Xte_R))

  mean = np.mean(Xtr, axis=0)
  std = np.std(Xtr, axis=0)

  std[std==0] = 1

  Xtr_noise_stan = (Xtr - mean) / std
  Xte_noise_stan = (Xte - mean) / std

  print("\nMLP H=8 10 inputs")

  start_time = time.perf_counter()
  weights, history = mlp_train(Xtr_noise_stan,Ytr_R,8)
  end_time = time.perf_counter()

  print(f"Train Time = {end_time-start_time}")

  for x in range(len(history)):
        errors = history[x]["error"]
        if(errors == 0):
          print(f"Reached 0 errors at epoch {x}")
          break

  w_o, w_h = weights["output"], weights["hidden"]
  o_Xtr, _, _, _ = mlp_forward(Xtr_noise_stan,w_h,w_o)      
  o_Xte, _, _, _ = mlp_forward(Xte_noise_stan,w_h,w_o)

  pred_Ytr = np.where(np.asarray(o_Xtr) > 0.5, 1, -1)
  pred_Yte = np.where(np.asarray(o_Xte) > 0.5, 1, -1)
  
  Ytr_errors = np.mean(pred_Ytr != Ytr_R)
  Yte_errors = np.mean(pred_Yte != Yte_R)

  print(f"Train Accuracy = {(1 - Ytr_errors)*100}")
  print(f"Test Accuracy = {(1 - Yte_errors)*100}\n")


  start_time = time.perf_counter()
  alpha, bias, history = SMO(Xtr_noise_stan,Ytr_R,kernel2)
  end_time = time.perf_counter()
  print(f"\nTrain Time for K2 10 inputs = {end_time-start_time}")

  Xtr_fx = getDecisionFunction(Xtr_noise_stan,Xtr_noise_stan,Ytr_R,kernel2,alpha,bias)

  getConfusionMatrixAndMargin(Xtr_noise_stan,Ytr_R,Xte_noise_stan,Yte_R, kernel2, alpha, bias)


  fig, axes = plt.subplots(1,2,figsize=(10,8))
  axes[0].hist(
    o_Xte.ravel(),
    bins=20
  )
  axes[0].axvline(0.5,color="red",linestyle="--",label="Decision Threshold")
  axes[0].set_title("Test MLP Outputs")
  axes[0].set_xlabel("Output")
  axes[0].set_ylabel("Count")

  axes[1].hist(Xtr_fx, bins=20)
  axes[1].axvline(0,color="red",linestyle="--",label="Decision Boundary")
  axes[1].set_title("SMO Decision Values")
  axes[1].set_xlabel("Decision Values")
  axes[1].set_ylabel("Count")
  plt.savefig(f"8col_Noise_Hist_MLP_SMO.png")
  plt.close()

  grid_noise_0 = np.zeros(8)

  xx, yy, grid = getGrid(Xtr_noise_stan)
  grid_noise = np.column_stack((grid,np.tile(grid_noise_0, (len(grid),1)))) # column stack grid with noise to get decision function values

  slice_mlp, _, _, _ = mlp_forward(grid_noise,w_h,w_o)
  slice_mlp = slice_mlp.reshape(xx.shape)

  slice_smo = getDecisionFunction(grid_noise,Xtr_noise_stan,Ytr_R,kernel2,alpha,bias)
  slice_smo = slice_smo.reshape(xx.shape)

  fig, axes = plt.subplots(1,2,figsize=(10,8))
  axes[0].contourf(xx,yy,slice_mlp,levels=30) 
  axes[0].contour(xx,yy,slice_mlp,levels=[0.5], colors="black") 
  axes[0].scatter(Xtr_R_stan[:, 0],Xtr_R_stan[:,1], c=Ytr_R, cmap="viridis", marker="o") # scatter plot x0,x1
  axes[0].set_title("MLP 10 Input Slice")
  axes[0].set_xlabel("X1")
  axes[0].set_ylabel("X2")

  axes[1].contourf(xx,yy,slice_smo,levels=30) 
  axes[1].contour(xx,yy,slice_smo,levels=[-1,0,1], linestyles=['--','-','--'], colors="black") 
  axes[1].scatter(Xtr_R_stan[:, 0],Xtr_R_stan[:,1], c=Ytr_R, cmap="viridis", marker="o") # scatter plot x0,x1
  axes[1].set_title("SMO 10 Input Slice")
  axes[1].set_xlabel("X1")
  axes[1].set_ylabel("X2")
  plt.savefig(f"8col_Noise_Slice_MLP_SMO.png")
  plt.close()

  print("\nMLP H=8 No noise")
  
  start_time = time.perf_counter()
  weights, history = mlp_train(Xtr_R_stan,Ytr_R,8)
  end_time = time.perf_counter()

  print(f"Train Time = {end_time-start_time}")

  for x in range(len(history)):
      errors = history[x]["error"]
      if(errors == 0):
        print(f"Reached 0 errors at epoch {x}")
        break

  w_o, w_h = weights["output"], weights["hidden"]
  o_Xtr, _, _, _ = mlp_forward(Xtr_R_stan,w_h,w_o)      
  o_Xte, _, _, _ = mlp_forward(Xte_R_stan,w_h,w_o)

  pred_Ytr = np.where(np.asarray(o_Xtr) > 0.5, 1, -1)
  pred_Yte = np.where(np.asarray(o_Xte) > 0.5, 1, -1)
  
  Ytr_errors = np.mean(pred_Ytr != Ytr_R)
  Yte_errors = np.mean(pred_Yte != Yte_R)

  print(f"Train Accuracy = {(1 - Ytr_errors)*100}")
  print(f"Test Accuracy = {(1 - Yte_errors)*100}\n")


  start_time = time.perf_counter()
  alpha, bias, history = SMO(Xtr_R_stan,Ytr_R,kernel2)
  end_time = time.perf_counter()
  print(f"\nTrain Time for K2 No noise = {end_time-start_time}")

  getConfusionMatrixAndMargin(Xtr_R_stan,Ytr_R,Xte_R_stan,Yte_R, kernel2, alpha, bias)

  Xtr_fx = getDecisionFunction(Xtr_R_stan,Xtr_R_stan,Ytr_R,kernel2,alpha,bias)

  fig, axes = plt.subplots(1,2,figsize=(10,8))
  axes[0].hist(
    o_Xte.ravel(),
    bins=20
  )
  axes[0].axvline(0.5,color="red",linestyle="--",label="Decision Threshold")
  axes[0].set_title("Test MLP Outputs")
  axes[0].set_xlabel("Output")
  axes[0].set_ylabel("Count")

  axes[1].hist(Xtr_fx, bins=20)
  axes[1].axvline(0,color="red",linestyle="--",label="Decision Boundary")
  axes[1].set_title("SMO Decision Values")
  axes[1].set_xlabel("Decision Values")
  axes[1].set_ylabel("Count")
  plt.savefig(f"No_Noise_Hist_MLP_SMO.png")
  plt.close()






  
      


  