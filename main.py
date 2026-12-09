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
      # sv = np.where(a > eps)[0]
      # b_values = []

      # for s in sv:
      #   ayK = 0.0
      #   for j in range(len(a)):
      #     ayK += a[j] * y[j] * K[j,s]
      #   b_values.append(y[s] - ayK)

      # if (len(b_values) > 0):
      #   b = np.mean(b_values)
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

def getGrid(Xtr, margin=0.5, resolution=300, scale=1):
    # get the data boundaries
    xmin, ymin = Xtr[:, :2].min(axis=0)
    xmax, ymax = Xtr[:, :2].max(axis=0)

    # extend the region when needed
    xcenter = (xmin + xmax) / 2
    ycenter = (ymin + ymax) / 2

    xwidth = (xmax - xmin) * scale / 2
    ywidth = (ymax - ymin) * scale / 2

    xmin = xcenter - xwidth - margin
    xmax = xcenter + xwidth + margin
    ymin = ycenter - ywidth - margin
    ymax = ycenter + ywidth + margin

    # create the grid
    xrange = np.linspace(xmin, xmax, resolution)
    yrange = np.linspace(ymin, ymax, resolution)

    xx, yy = np.meshgrid(xrange, yrange)
    grid = np.c_[xx.ravel(), yy.ravel()]

    return xx, yy, grid

# def getDecisionFunction(grid, Xtr, Ytr, kernel, alpha, bias):

#   # get the decision matrix over the grid
#   decision_function = []
#   for g in grid: 
#     fx = 0.0
#     for index, x in enumerate(Xtr):
#       fx += alpha[index] * Ytr[index] * kernel(x,g) # iterate through all Xtr values and append to the fx 
#     fx += bias # add the bias after taking the sum of all the product values based on index and x for decision function
#     decision_function.append(fx) # add decision function values to match the grid size

#   return np.asarray(decision_function)
def getDecisionFunction(grid, Xtr, Ytr, kernel, alpha, bias):

    # calculate decision values using matrix multiplication
    return kernel(grid, Xtr) @ (alpha * Ytr) + bias

def checkSMOConvergence(Xtr, Ytr, kernel, alpha, bias,
                        eps=1e-8, tau=1e-3):

    # calculate the decision values
    fx = getDecisionFunction(
        Xtr, Xtr, Ytr, kernel, alpha, bias
    )

    yfx = Ytr * fx

    # calculate KKT violations
    violations = np.zeros_like(alpha)

    sv = alpha > eps

    violations[sv] = np.abs(yfx[sv] - 1)

    violations[~sv] = np.maximum(
        0, 1 - yfx[~sv]
    )

    max_violation = np.max(violations)

    # check the alpha constraints
    equality = abs(np.sum(alpha * Ytr)) <= eps
    nonnegative = np.all(alpha >= -eps)

    converged = (
        max_violation < tau
        and equality
        and nonnegative
    )

    return converged, max_violation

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

def predictMLP(X, weights):

    outputs, _, _, _ = mlp_forward(
        X, weights["hidden"], weights["output"]
    )

    predictions = np.where(outputs > 0.5, 1, -1)

    return outputs, predictions
def checkMLPConvergence(history):

    # check the training error of the last 20 epochs
    last_errors = [
        h["error"] for h in history[-20:]
    ]

    return bool(np.all(np.array(last_errors) == 0))
def plotDecisionSurface(ax, Xtr, Ytr, model,
                        title, margin=0.5, scale=1):

    xx, yy, grid = getGrid(
        Xtr, margin=margin,
        resolution=200, scale=scale
    )

    if model["type"] == "MLP":

        # calculate the network outputs
        outputs, _ = predictMLP(
            grid, model["weights"]
        )

        Z = outputs.reshape(xx.shape)

        # continuous output from 0 to 1
        surface = ax.contourf(
            xx, yy, Z,
            levels=np.linspace(0, 1, 21),
            cmap="coolwarm",
            vmin=0, vmax=1
        )

        # decision boundary
        ax.contour(
            xx, yy, Z,
            levels=[0.5],
            colors="black",
            linewidths=2
        )

    else:

        # calculate the SVM decision values
        outputs = getDecisionFunction(
            grid, Xtr, Ytr,
            model["kernel"],
            model["alpha"],
            model["bias"]
        )

        Z = outputs.reshape(xx.shape)

        # use a symmetric color scale around zero
        limit = max(np.max(np.abs(Z)), 1)

        surface = ax.contourf(
            xx, yy, Z,
            levels=np.linspace(-limit, limit, 41),
            cmap="coolwarm"
        )

        # decision boundary and margins
        ax.contour(
            xx, yy, Z,
            levels=[-1, 0, 1],
            colors="black",
            linestyles=["dashed", "solid", "dashed"],
            linewidths=[1, 2, 1]
        )

    # plot negative training examples
    ax.scatter(
        Xtr[Ytr == -1, 0],
        Xtr[Ytr == -1, 1],
        color="blue",
        edgecolors="black",
        s=25,
        label="-1"
    )

    # plot positive training examples
    ax.scatter(
        Xtr[Ytr == 1, 0],
        Xtr[Ytr == 1, 1],
        color="red",
        edgecolors="black",
        s=25,
        label="+1"
    )

    # circle the support vectors
    if model["type"] == "SMO":

        sv = model["alpha"] > 1e-8

        ax.scatter(
            Xtr[sv, 0],
            Xtr[sv, 1],
            s=85,
            facecolors="none",
            edgecolors="black",
            linewidths=1.2,
            label="Support vectors"
        )

    ax.set_title(title)
    ax.set_xlabel("X1")
    ax.set_ylabel("X2")

    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())

    ax.set_aspect("equal", adjustable="box")

    plt.colorbar(surface, ax=ax)

    ax.legend(loc="best", fontsize=7)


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

  # # Problem 1b. 3 
  # Xtr_D4, Xte, Ytr_D4, Yte = train_test_split(X_tr_IVV_stan,Y_tr_IVV,test_size=0.2, random_state=42, stratify=Y_tr_IVV)

  # Xval_D4, Xte_D4, Yval_D4, Yte_D4 = train_test_split(Xte,Yte,test_size=0.5, random_state=42, stratify=Yte) #split the test and validation 50/50 of the 20% from IVV Dataset
  # split dataset 4 into 60% train, 20% validation, 20% test
  Xtr_D4, Xtemp_D4, Ytr_D4, Ytemp_D4 = train_test_split(
      X_tr_IVV, Y_tr_IVV,
      test_size=0.4,
      random_state=42,
      stratify=Y_tr_IVV
  )

  Xval_D4, Xte_D4, Yval_D4, Yte_D4 = train_test_split(
      Xtemp_D4, Ytemp_D4,
      test_size=0.5,
      random_state=42,
      stratify=Ytemp_D4
  )

  # standardize using training statistics only
  mean_D4 = np.mean(Xtr_D4, axis=0)
  std_D4 = np.std(Xtr_D4, axis=0)
  std_D4[std_D4 == 0] = 1

  Xtr_D4 = (Xtr_D4 - mean_D4) / std_D4
  Xval_D4 = (Xval_D4 - mean_D4) / std_D4
  Xte_D4 = (Xte_D4 - mean_D4) / std_D4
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

  # Problem 2a/b

  datasets = {
      "Iris": (
          Xtr_ISV_stan, Ytr_ISV,
          Xte_ISV_stan, Yte_ISV
      ),

      "XOR": (
          Xtr_XOR_stan, Ytr_XOR,
          Xte_XOR_stan, Yte_XOR
      ),

      "Rings": (
          Xtr_R_stan, Ytr_R,
          Xte_R_stan, Yte_R
      )
  }

  # experiment parameters
  H = 8
  eta = 0.3
  momentum = 0.3
  epochs = 1000

  eps = 1e-8
  tau = 1e-3
  T = 1000
  seed = 42

  mlp_seeds = [42, 0, 1, 2, 3]

  # store models for later problems
  results_2 = {}

  # store comparison table rows
  comparison_rows = []

  # store the individual MLP runs
  mlp_seed_rows = []

  # create the nine panels
  fig, axes = plt.subplots(
      3, 3, figsize=(19, 16)
  )
  for row, (name, data) in enumerate(datasets.items()):

      Xtr, Ytr, Xte, Yte = data

      results_2[name] = {}

      print("\n" + "=" * 60)
      print("Dataset:", name)
      print("=" * 60)

      # train MLP with five seeds
      mlp_accuracies = []
      mlp_times = []
      mlp_convergences = []

      for current_seed in mlp_seeds:

          start = time.perf_counter()

          weights, history = mlp_train(
              Xtr, Ytr, H,
              eta=eta,
              alpha=momentum,
              epochs=epochs,
              seed=current_seed
          )

          training_time = time.perf_counter() - start

          # get training and test predictions
          _, train_pred = predictMLP(Xtr, weights)
          _, test_pred = predictMLP(Xte, weights)

          train_acc = accuracy_score(Ytr, train_pred)
          test_acc = accuracy_score(Yte, test_pred)

          converged = checkMLPConvergence(history)

          mlp_accuracies.append(test_acc * 100)
          mlp_times.append(training_time)
          mlp_convergences.append(converged)

          mlp_seed_rows.append({
              "Dataset": name,
              "Seed": current_seed,
              "Converged": converged,
              "Epochs": len(history),
              "Training Accuracy (%)": train_acc * 100,
              "Test Accuracy (%)": test_acc * 100,
              "Time (s)": training_time
          })

          print(
              f"MLP seed={current_seed}: "
              f"test accuracy={test_acc * 100:.2f}%, "
              f"time={training_time:.4f}s"
          )

          # keep seed 42 for the plots and later problems
          if current_seed == seed:

              results_2[name]["MLP"] = {
                  "type": "MLP",
                  "weights": weights,
                  "history": history,
                  "converged": converged,
                  "time": training_time,
                  "train_accuracy": train_acc,
                  "test_accuracy": test_acc,
                  "train_confusion": confusion_matrix(
                      Ytr, train_pred, labels=[-1, 1]
                  ),
                  "test_confusion": confusion_matrix(
                      Yte, test_pred, labels=[-1, 1]
                  )
              }

      # get the representative MLP model
      mlp_model = results_2[name]["MLP"]

      number_weights = (
          mlp_model["weights"]["hidden"].size
          + mlp_model["weights"]["output"].size
      )

      # calculate mean and standard deviation
      mean_acc = np.mean(mlp_accuracies)
      std_acc = np.std(mlp_accuracies, ddof=1)

      mean_time = np.mean(mlp_times)
      std_time = np.std(mlp_times, ddof=1)

      comparison_rows.append({
          "Dataset": name,
          "Model": "MLP H=8",
          "Converged": mlp_model["converged"],
          "Iterations/Epochs": epochs,
          "Weights": number_weights,
          "Support Vectors": None,
          "Bias": None,
          "Margin": None,
          "Time (s)": mlp_model["time"],
          "Test Accuracy (%)":
              mlp_model["test_accuracy"] * 100,
          "Mean Accuracy (%)": mean_acc,
          "Std Accuracy (%)": std_acc,
          "Mean Time (s)": mean_time,
          "Std Time (s)": std_time,
          "Converged Runs": sum(mlp_convergences),
          "Train Confusion":
              mlp_model["train_confusion"].tolist(),
          "Test Confusion":
              mlp_model["test_confusion"].tolist()
      })

      print("\nMLP test confusion matrix (seed 42):")
      print(mlp_model["test_confusion"])

      print(f"Mean accuracy: {mean_acc:.2f}%")
      print(f"Standard deviation: {std_acc:.2f}%")

      # plot MLP decision surface
      plotDecisionSurface(
          axes[row, 0],
          Xtr, Ytr,
          mlp_model,
          f"{name} - MLP H=8"
      )

      # train SMO with both kernels
      kernels = {
          "K1": kernel1,
          "K2": kernel2
      }

      for col, (kernel_name, kernel) in enumerate(
          kernels.items(), start=1
      ):

          print(f"\nTraining SMO {kernel_name}")

          start = time.perf_counter()

          alphas, bias, history = SMO(
              Xtr, Ytr, kernel,
              eps=eps,
              tau=tau,
              T=T,
              seed=seed
          )

          training_time = time.perf_counter() - start

          # check KKT convergence
          converged, max_violation = checkSMOConvergence(
              Xtr, Ytr, kernel,
              alphas, bias,
              eps=eps, tau=tau
          )

          # get training decision values
          train_fx = getDecisionFunction(
              Xtr, Xtr, Ytr,
              kernel, alphas, bias
          )

          # get test decision values
          test_fx = getDecisionFunction(
              Xte, Xtr, Ytr,
              kernel, alphas, bias
          )

          train_pred = np.where(train_fx >= 0, 1, -1)
          test_pred = np.where(test_fx >= 0, 1, -1)

          train_acc = accuracy_score(Ytr, train_pred)
          test_acc = accuracy_score(Yte, test_pred)

          train_cm = confusion_matrix(
              Ytr, train_pred, labels=[-1, 1]
          )

          test_cm = confusion_matrix(
              Yte, test_pred, labels=[-1, 1]
          )

          # count support vectors
          number_sv = np.sum(alphas > eps)

          # calculate the norm of w
          K = kernel(Xtr, Xtr)
          ay = alphas * Ytr

          w_norm_squared = float(ay @ K @ ay)
          w_norm = np.sqrt(max(w_norm_squared, 0))

          # only report a valid margin if converged
          margin_width = (
              2 / w_norm
              if converged and w_norm > eps
              else None
          )

          # save the trained model
          smo_model = {
              "type": "SMO",
              "kernel": kernel,
              "alpha": alphas,
              "bias": bias,
              "history": history,
              "converged": converged,
              "max_violation": max_violation,
              "time": training_time,
              "train_accuracy": train_acc,
              "test_accuracy": test_acc,
              "train_confusion": train_cm,
              "test_confusion": test_cm,
              "support_vectors": number_sv,
              "margin": margin_width
          }

          results_2[name][kernel_name] = smo_model

          comparison_rows.append({
              "Dataset": name,
              "Model": f"SMO {kernel_name}",
              "Converged": converged,
              "Iterations/Epochs": len(history),
              "Weights": None,
              "Support Vectors": number_sv,
              "Bias": bias,
              "Margin": margin_width,
              "Time (s)": training_time,
              "Test Accuracy (%)": test_acc * 100,
              "Mean Accuracy (%)": None,
              "Std Accuracy (%)": None,
              "Mean Time (s)": None,
              "Std Time (s)": None,
              "Converged Runs": None,
              "Train Confusion": train_cm.tolist(),
              "Test Confusion": test_cm.tolist()
          })

          print("Converged:", converged)
          print("Maximum KKT violation:", max_violation)
          print("Support vectors:", number_sv)
          print("Bias:", bias)
          print("Margin:", margin_width)
          print("Training time:", training_time)
          print("Test accuracy:", test_acc * 100)

          print("Test confusion matrix:")
          print(test_cm)

          # check the norm identity at the optimum
          if converged:
              print("||w||^2:", w_norm_squared)
              print("Sum of alphas:", np.sum(alphas))

          # label models that did not converge
          title = f"{name} - SMO {kernel_name}"

          if not converged:
              title += "\n(Not converged)"

          plotDecisionSurface(
              axes[row, col],
              Xtr, Ytr,
              smo_model,
              title
          )

  # save the decision surface figure
  fig.suptitle(
      "Problem 2(a) - MLP vs SMO Decision Surfaces",
      fontsize=18
  )

  fig.tight_layout(rect=[0, 0, 1, 0.96])

  fig.savefig(
      "Problem2a_Decision_Surfaces.png",
      dpi=200,
      bbox_inches="tight"
  )

  plt.close(fig)

  # create the comparison table
  comparison_df = pd.DataFrame(comparison_rows)

  comparison_df.to_csv(
      "Problem2b_Comparison.csv",
      index=False
  )

  # save individual MLP seed results
  mlp_seeds_df = pd.DataFrame(mlp_seed_rows)

  mlp_seeds_df.to_csv(
      "Problem2b_MLP_5_Seeds.csv",
      index=False
  )

  # print the final comparison
  print("\n" + "=" * 70)
  print("PROBLEM 2(b) - FINAL COMPARISON")
  print("=" * 70)

  print(comparison_df.round(4).to_string(index=False))

  print("\nMLP FIVE-SEED RESULTS")
  print(mlp_seeds_df.round(4).to_string(index=False))

  print("\nProblem 2(a) and 2(b) completed.")


  # Problem 2c - capacity on rings

  print("\n" + "=" * 60)
  print("PROBLEM 2(c) - CAPACITY")
  print("=" * 60)

  Xtr, Ytr, Xte, Yte = datasets["Rings"]

  capacity_rows = []
  capacity_models = {}

  fig, axes = plt.subplots(2, 4, figsize=(22, 11))

  # train MLP with different hidden layer sizes
  for col, h in enumerate([2, 3, 4, 16]):

      print(f"\nTraining MLP H={h}")

      start = time.perf_counter()

      weights, history = mlp_train(
          Xtr, Ytr, h,
          eta=eta,
          alpha=momentum,
          epochs=epochs,
          seed=42
      )

      training_time = time.perf_counter() - start

      _, train_pred = predictMLP(Xtr, weights)
      _, test_pred = predictMLP(Xte, weights)

      train_pred = train_pred.ravel()
      test_pred = test_pred.ravel()

      train_acc = np.mean(train_pred == Ytr)
      test_acc = np.mean(test_pred == Yte)

      converged = checkMLPConvergence(history)

      model = {
          "type": "MLP",
          "weights": weights,
          "history": history,
          "converged": converged
      }

      capacity_models[f"MLP H={h}"] = model

      capacity_rows.append({
          "Model": "MLP",
          "H or Degree": h,
          "Converged": converged,
          "Iterations/Epochs": len(history),
          "Weights": (
              weights["hidden"].size
              + weights["output"].size
          ),
          "Support Vectors": None,
          "Train Accuracy (%)": train_acc * 100,
          "Test Accuracy (%)": test_acc * 100,
          "Time (s)": training_time
      })

      print(f"Train accuracy: {train_acc * 100:.2f}%")
      print(f"Test accuracy: {test_acc * 100:.2f}%")
      print("Converged:", converged)

      plotDecisionSurface(
          axes[0, col], Xtr, Ytr, model,
          f"MLP H={h}\nTest acc={test_acc * 100:.2f}%"
      )

  # train SMO with different polynomial degrees
  for col, degree in enumerate([1, 2, 3, 4]):

      print(f"\nTraining SMO degree={degree}")

      # polynomial kernel for the current degree
      def poly_kernel(X, Z, d=degree):
          return (X @ Z.T + 1) ** d

      start = time.perf_counter()

      alphas, bias, history = SMO(
          Xtr, Ytr, poly_kernel,
          eps=eps,
          tau=tau,
          T=T,
          seed=42
      )

      training_time = time.perf_counter() - start

      converged, max_violation = checkSMOConvergence(
          Xtr, Ytr, poly_kernel,
          alphas, bias,
          eps=eps, tau=tau
      )

      train_fx = getDecisionFunction(
          Xtr, Xtr, Ytr,
          poly_kernel, alphas, bias
      )

      test_fx = getDecisionFunction(
          Xte, Xtr, Ytr,
          poly_kernel, alphas, bias
      )

      train_pred = np.where(train_fx >= 0, 1, -1)
      test_pred = np.where(test_fx >= 0, 1, -1)

      train_acc = np.mean(train_pred == Ytr)
      test_acc = np.mean(test_pred == Yte)

      model = {
          "type": "SMO",
          "kernel": poly_kernel,
          "alpha": alphas,
          "bias": bias,
          "history": history,
          "converged": converged
      }

      capacity_models[f"SMO d={degree}"] = model

      capacity_rows.append({
          "Model": "SMO",
          "H or Degree": degree,
          "Converged": converged,
          "Iterations/Epochs": len(history),
          "Weights": None,
          "Support Vectors": np.sum(alphas > eps),
          "Train Accuracy (%)": train_acc * 100,
          "Test Accuracy (%)": test_acc * 100,
          "Time (s)": training_time
      })

      print(f"Train accuracy: {train_acc * 100:.2f}%")
      print(f"Test accuracy: {test_acc * 100:.2f}%")
      print("Converged:", converged)
      print("Maximum KKT violation:", max_violation)

      title = (
          f"SMO degree={degree}\n"
          f"Test acc={test_acc * 100:.2f}%"
      )

      if not converged:
          title += "\n(Not converged)"

      plotDecisionSurface(
          axes[1, col], Xtr, Ytr, model, title
      )

  fig.suptitle("Problem 2(c) - Capacity on Rings", fontsize=18)
  fig.tight_layout()

  fig.savefig(
      "Problem2c_Capacity.png",
      dpi=200,
      bbox_inches="tight"
  )

  plt.close(fig)

  # save the capacity comparison
  capacity_df = pd.DataFrame(capacity_rows)

  capacity_df.to_csv(
      "Problem2c_Capacity.csv",
      index=False
  )

  print("\nCAPACITY COMPARISON")
  print(capacity_df.round(4).to_string(index=False))

  # find the smallest models separating the training data
  for method in ["MLP", "SMO"]:

      successful = capacity_df[
          (capacity_df["Model"] == method)
          & (capacity_df["Train Accuracy (%)"] == 100)
      ]

      if method == "SMO":
          successful = successful[successful["Converged"]]

      if len(successful) > 0:
          print(
              f"Smallest successful {method}:",
              successful["H or Degree"].min()
          )
      else:
          print(f"No successful {method} configuration")

  print("\nProblem 2(c) completed.")


  # Problem 2d - look inside the models

  print("\n" + "=" * 60)
  print("PROBLEM 2(d) - INSIDE THE MODELS")
  print("=" * 60)

  fig, axes = plt.subplots(2, 2, figsize=(14, 12))

  quadratic_rows = []
  hidden_rows = []

  for row, name in enumerate(["XOR", "Rings"]):

      Xtr, Ytr, Xte, Yte = datasets[name]

      # reuse trained models from problem 2a
      mlp_model = results_2[name]["MLP"]
      smo_model = results_2[name]["K2"]

      # part 1 - hidden unit lines
      ax = axes[row, 0]

      plotDecisionSurface(
          ax, Xtr, Ytr, mlp_model,
          f"{name} - MLP Hidden Units"
      )

      hidden_weights = mlp_model["weights"]["hidden"]
      output_weights = mlp_model["weights"]["output"].ravel()

      # keep original plot limits
      xlim = ax.get_xlim()
      ylim = ax.get_ylim()

      x_line = np.linspace(xlim[0], xlim[1], 300)

      colors = plt.cm.tab10(
          np.arange(len(hidden_weights)) % 10
      )

      print(f"\n{name} - Hidden unit equations")

      for j, w in enumerate(hidden_weights):

          w0, w1, w2 = w

          print(
              f"Hidden unit {j + 1}: "
              f"{w0:.6f} + ({w1:.6f})x1 "
              f"+ ({w2:.6f})x2 = 0"
          )

          hidden_rows.append({
              "Dataset": name,
              "Hidden Unit": j + 1,
              "Bias": w0,
              "X1 Weight": w1,
              "X2 Weight": w2,
              "Output Weight": output_weights[j + 1]
          })

          # calculate the hidden unit line
          if abs(w2) > 1e-10:

              y_line = -(w0 + w1 * x_line) / w2

              ax.plot(
                  x_line, y_line,
                  linestyle="--",
                  color=colors[j],
                  linewidth=1.3,
                  label=f"Hidden {j + 1}"
              )

          # handle vertical lines
          elif abs(w1) > 1e-10:

              ax.axvline(
                  -w0 / w1,
                  linestyle="--",
                  color=colors[j],
                  linewidth=1.3,
                  label=f"Hidden {j + 1}"
              )

      ax.set_xlim(xlim)
      ax.set_ylim(ylim)

      ax.legend(
          fontsize=7,
          loc="best",
          ncol=2
      )

      print("Output weights:", output_weights)

      # part 2 - SMO quadratic coefficients
      ax = axes[row, 1]

      plotDecisionSurface(
          ax, Xtr, Ytr, smo_model,
          f"{name} - SMO K2 Quadratic Boundary"
      )

      alphas = smo_model["alpha"]
      bias = smo_model["bias"]

      ay = alphas * Ytr

      x1 = Xtr[:, 0]
      x2 = Xtr[:, 1]

      # expand the polynomial kernel
      A = np.sum(ay * x1 ** 2)
      B = 2 * np.sum(ay * x1 * x2)
      C = np.sum(ay * x2 ** 2)
      D = 2 * np.sum(ay * x1)
      E = 2 * np.sum(ay * x2)
      F = np.sum(ay) + bias

      discriminant = B ** 2 - 4 * A * C

      if np.isclose(discriminant, 0, atol=1e-8):
          conic = "Parabola type"
      elif discriminant > 0:
          conic = "Hyperbola type"
      else:
          conic = "Ellipse type"

      print(f"\n{name} - SMO quadratic equation")

      print(
          f"{A:.6f} x1^2 "
          f"+ ({B:.6f}) x1*x2 "
          f"+ ({C:.6f}) x2^2 "
          f"+ ({D:.6f}) x1 "
          f"+ ({E:.6f}) x2 "
          f"+ ({F:.6f}) = 0"
      )

      print("Discriminant:", discriminant)
      print("Conic:", conic)

      # verify the expanded equation against the SMO function
      expanded_fx = (
          A * x1 ** 2
          + B * x1 * x2
          + C * x2 ** 2
          + D * x1
          + E * x2
          + F
      )

      original_fx = getDecisionFunction(
          Xtr, Xtr, Ytr,
          smo_model["kernel"],
          alphas, bias
      )

      max_difference = np.max(
          np.abs(expanded_fx - original_fx)
      )

      print("Maximum expansion difference:", max_difference)

      quadratic_rows.append({
          "Dataset": name,
          "A": A,
          "B": B,
          "C": C,
          "D": D,
          "E": E,
          "F": F,
          "Discriminant": discriminant,
          "Conic": conic,
          "Verification Error": max_difference
      })

      ax.set_title(f"{name} - SMO K2 ({conic})")

  fig.suptitle(
      "Problem 2(d) - Inside the Models",
      fontsize=18
  )

  fig.tight_layout()

  fig.savefig(
      "Problem2d_Inside_Models.png",
      dpi=200,
      bbox_inches="tight"
  )

  plt.close(fig)

  pd.DataFrame(quadratic_rows).to_csv(
      "Problem2d_Quadratic_Equations.csv",
      index=False
  )

  pd.DataFrame(hidden_rows).to_csv(
      "Problem2d_Hidden_Weights.csv",
      index=False
  )

  print("\nProblem 2(d) completed.")


  # Problem 2e - overlapping classes

  print("\n" + "=" * 60)
  print("PROBLEM 2(e) - OVERLAPPING CLASSES")
  print("=" * 60)

  # reuse the same split from problem 1c
  Xtr = Xtr_D4
  Ytr = Ytr_D4
  Xte = Xte_D4
  Yte = Yte_D4

  print("Training examples:", len(Xtr))
  print("Validation examples:", len(Xval_D4))
  print("Test examples:", len(Xte))

  # train MLP with H=4
  start = time.perf_counter()

  weights, history = mlp_train(
      Xtr, Ytr, 4,
      eta=eta,
      alpha=momentum,
      epochs=epochs,
      seed=42
  )

  mlp_time = time.perf_counter() - start

  _, mlp_train_pred = predictMLP(Xtr, weights)
  _, mlp_test_pred = predictMLP(Xte, weights)

  mlp_train_pred = mlp_train_pred.ravel()
  mlp_test_pred = mlp_test_pred.ravel()

  mlp_train_acc = np.mean(mlp_train_pred == Ytr)
  mlp_test_acc = np.mean(mlp_test_pred == Yte)

  mlp_train_cm = confusion_matrix(
      Ytr, mlp_train_pred, labels=[-1, 1]
  )

  mlp_test_cm = confusion_matrix(
      Yte, mlp_test_pred, labels=[-1, 1]
  )

  mlp_model = {
      "type": "MLP",
      "weights": weights,
      "history": history
  }

  # train soft margin SVM
  svc = SVC(
      kernel="poly",
      degree=2,
      gamma=1,
      coef0=1,
      C=1,
      random_state=42
  )

  start = time.perf_counter()

  svc.fit(Xtr, Ytr)

  svc_time = time.perf_counter() - start

  svc_train_pred = svc.predict(Xtr)
  svc_test_pred = svc.predict(Xte)

  svc_train_acc = np.mean(svc_train_pred == Ytr)
  svc_test_acc = np.mean(svc_test_pred == Yte)

  svc_train_cm = confusion_matrix(
      Ytr, svc_train_pred, labels=[-1, 1]
  )

  svc_test_cm = confusion_matrix(
      Yte, svc_test_pred, labels=[-1, 1]
  )

  # print MLP results
  print("\nMLP H=4")
  print(f"Train accuracy: {mlp_train_acc * 100:.2f}%")
  print(f"Test accuracy: {mlp_test_acc * 100:.2f}%")
  print(f"Training time: {mlp_time:.4f}s")

  print("Train confusion matrix:")
  print(mlp_train_cm)

  print("Test confusion matrix:")
  print(mlp_test_cm)

  # print SVC results
  print("\nSoft-margin SVC")
  print(f"Train accuracy: {svc_train_acc * 100:.2f}%")
  print(f"Test accuracy: {svc_test_acc * 100:.2f}%")
  print(f"Training time: {svc_time:.4f}s")
  print("Support vectors:", len(svc.support_))

  print("Train confusion matrix:")
  print(svc_train_cm)

  print("Test confusion matrix:")
  print(svc_test_cm)

  # identify misclassified training examples
  mlp_wrong = np.where(mlp_train_pred != Ytr)[0]
  svc_wrong = np.where(svc_train_pred != Ytr)[0]

  both_wrong = np.intersect1d(mlp_wrong, svc_wrong)

  mlp_only = np.setdiff1d(mlp_wrong, svc_wrong)
  svc_only = np.setdiff1d(svc_wrong, mlp_wrong)

  print("\nMISCLASSIFIED TRAINING EXAMPLES")

  print("MLP wrong indices:", mlp_wrong)
  print("SVC wrong indices:", svc_wrong)
  print("Both models wrong:", both_wrong)
  print("Only MLP wrong:", mlp_only)
  print("Only SVC wrong:", svc_only)

  print(
      "Same misclassified points:",
      np.array_equal(mlp_wrong, svc_wrong)
  )

  # save individual misclassified points
  misclassified_df = pd.DataFrame({
      "Training Index": np.arange(len(Xtr)),
      "X1": Xtr[:, 0],
      "X2": Xtr[:, 1],
      "Actual Label": Ytr,
      "MLP Prediction": mlp_train_pred,
      "SVC Prediction": svc_train_pred,
      "MLP Misclassified": mlp_train_pred != Ytr,
      "SVC Misclassified": svc_train_pred != Ytr
  })

  misclassified_df = misclassified_df[
      misclassified_df["MLP Misclassified"]
      | misclassified_df["SVC Misclassified"]
  ]

  misclassified_df.to_csv(
      "Problem2e_Misclassified_Points.csv",
      index=False
  )

  # create both decision surfaces
  fig, axes = plt.subplots(1, 2, figsize=(14, 6))

  # MLP surface
  plotDecisionSurface(
      axes[0], Xtr, Ytr, mlp_model,
      f"MLP H=4 - Test acc={mlp_test_acc * 100:.2f}%"
  )

  # highlight MLP misclassified training points
  axes[0].scatter(
      Xtr[mlp_wrong, 0],
      Xtr[mlp_wrong, 1],
      marker="x",
      color="black",
      s=90,
      linewidths=2,
      label="Misclassified"
  )

  axes[0].legend(fontsize=8)

  # SVC surface
  xx, yy, grid = getGrid(
      Xtr,
      margin=0.5,
      resolution=200
  )

  Z = svc.decision_function(grid).reshape(xx.shape)

  limit = max(np.max(np.abs(Z)), 1)

  surface = axes[1].contourf(
      xx, yy, Z,
      levels=np.linspace(-limit, limit, 41),
      cmap="coolwarm"
  )

  # decision boundary and margins
  axes[1].contour(
      xx, yy, Z,
      levels=[-1, 0, 1],
      colors="black",
      linestyles=["dashed", "solid", "dashed"],
      linewidths=[1, 2, 1]
  )

  # training points
  axes[1].scatter(
      Xtr[Ytr == -1, 0],
      Xtr[Ytr == -1, 1],
      color="blue",
      edgecolors="black",
      s=25,
      label="-1"
  )

  axes[1].scatter(
      Xtr[Ytr == 1, 0],
      Xtr[Ytr == 1, 1],
      color="red",
      edgecolors="black",
      s=25,
      label="+1"
  )

  # circle support vectors
  axes[1].scatter(
      svc.support_vectors_[:, 0],
      svc.support_vectors_[:, 1],
      s=85,
      facecolors="none",
      edgecolors="black",
      label="Support vectors"
  )

  # highlight SVC misclassified training points
  axes[1].scatter(
      Xtr[svc_wrong, 0],
      Xtr[svc_wrong, 1],
      marker="x",
      color="black",
      s=90,
      linewidths=2,
      label="Misclassified"
  )

  axes[1].set_title(
      f"Soft-margin SVC - Test acc={svc_test_acc * 100:.2f}%"
  )

  axes[1].set_xlabel("X1")
  axes[1].set_ylabel("X2")

  axes[1].set_xlim(xx.min(), xx.max())
  axes[1].set_ylim(yy.min(), yy.max())

  axes[1].set_aspect("equal", adjustable="box")
  axes[1].legend(fontsize=8)

  fig.colorbar(surface, ax=axes[1])

  fig.suptitle(
      "Problem 2(e) - Overlapping Classes",
      fontsize=16
  )

  fig.tight_layout()

  fig.savefig(
      "Problem2e_Overlapping_Classes.png",
      dpi=200,
      bbox_inches="tight"
  )

  plt.close(fig)

  # save comparison results
  overlap_df = pd.DataFrame([
      {
          "Model": "MLP H=4",
          "Train Accuracy (%)": mlp_train_acc * 100,
          "Test Accuracy (%)": mlp_test_acc * 100,
          "Train Misclassified": len(mlp_wrong),
          "Test Misclassified": np.sum(mlp_test_pred != Yte),
          "Train Confusion": mlp_train_cm.tolist(),
          "Test Confusion": mlp_test_cm.tolist(),
          "Support Vectors": None,
          "Time (s)": mlp_time
      },
      {
          "Model": "Soft-margin SVC",
          "Train Accuracy (%)": svc_train_acc * 100,
          "Test Accuracy (%)": svc_test_acc * 100,
          "Train Misclassified": len(svc_wrong),
          "Test Misclassified": np.sum(svc_test_pred != Yte),
          "Train Confusion": svc_train_cm.tolist(),
          "Test Confusion": svc_test_cm.tolist(),
          "Support Vectors": len(svc.support_),
          "Time (s)": svc_time
      }
  ])

  overlap_df.to_csv(
      "Problem2e_Comparison.csv",
      index=False
  )

  print("\nOVERLAPPING CLASSES COMPARISON")
  print(overlap_df.round(4).to_string(index=False))

  print("\nProblem 2(e) completed.")

  # Problem 3c.
    # Problem 3(a) - far from the data

  fig, axes = plt.subplots(2, 2, figsize=(13, 11))

  datasets_3a = [
      ("XOR", Xtr_XOR_stan, Ytr_XOR),
      ("Rings", Xtr_R_stan, Ytr_R)
  ]

  for row, (name, X, y) in enumerate(datasets_3a):

      y = np.asarray(y).ravel()

      # original data bounds
      lower = X.min(axis=0)
      upper = X.max(axis=0)

      width = upper - lower

      # extend the region to three times its original size
      new_lower = lower - width
      new_upper = upper + width

      xx, yy = np.meshgrid(
          np.linspace(new_lower[0], new_upper[0], 300),
          np.linspace(new_lower[1], new_upper[1], 300)
      )

      grid = np.column_stack((xx.ravel(), yy.ravel()))

      # retrieve the trained MLP
      mlp_model = results_2[name]["MLP"]
      weights = mlp_model["weights"]

      w_h = weights["hidden"]
      w_o = weights["output"]

      mlp_output, _, _, _ = mlp_forward(grid, w_h, w_o)
      mlp_surface = mlp_output.reshape(xx.shape)

      # retrieve the trained SMO K2
      smo_model = results_2[name]["K2"]

      alpha = np.asarray(smo_model["alpha"]).ravel()
      bias = smo_model["bias"]

      smo_output = getDecisionFunction(
          grid, X, y, kernel2, alpha, bias
      )

      smo_surface = smo_output.reshape(xx.shape)

      # MLP surface
      ax = axes[row, 0]

      cf = ax.contourf(
          xx, yy, mlp_surface,
          levels=np.linspace(0, 1, 21),
          cmap="coolwarm"
      )

      ax.contour(
          xx, yy, mlp_surface,
          levels=[0.5],
          colors="black"
      )

      fig.colorbar(cf, ax=ax)
      ax.set_title(f"{name} - MLP H=8")

      # SMO surface
      ax = axes[row, 1]

      limit = np.max(np.abs(smo_surface))

      cf = ax.contourf(
          xx, yy, smo_surface,
          levels=np.linspace(-limit, limit, 21),
          cmap="coolwarm"
      )

      ax.contour(
          xx, yy, smo_surface,
          levels=[-1, 0, 1],
          colors="black",
          linestyles=["--", "-", "--"]
      )

      # circle support vectors
      sv = alpha > 1e-6

      ax.scatter(
          X[sv, 0], X[sv, 1],
          facecolors="none",
          edgecolors="black",
          s=90,
          label="Support vectors"
      )

      fig.colorbar(cf, ax=ax)
      ax.set_title(f"{name} - SMO K2")

      # same plotting settings for both models
      for ax in axes[row]:

          ax.scatter(
              X[y == -1, 0], X[y == -1, 1],
              c="blue", s=15, label="-1"
          )

          ax.scatter(
              X[y == 1, 0], X[y == 1, 1],
              c="red", s=15, label="+1"
          )

          # show original data region
          ax.plot(
              [lower[0], upper[0], upper[0],
               lower[0], lower[0]],
              [lower[1], lower[1], upper[1],
               upper[1], lower[1]],
              color="black",
              linestyle=":",
              label="Original data region"
          )

          ax.set_xlim(new_lower[0], new_upper[0])
          ax.set_ylim(new_lower[1], new_upper[1])
          ax.set_aspect("equal")
          ax.set_xlabel("X1")
          ax.set_ylabel("X2")
          ax.legend(fontsize=8)

      # numerical evidence for the report
      outside = (
          (grid[:, 0] < lower[0]) |
          (grid[:, 0] > upper[0]) |
          (grid[:, 1] < lower[1]) |
          (grid[:, 1] > upper[1])
      )

      far_mlp = mlp_output.ravel()[outside]
      far_smo = smo_output.ravel()[outside]

      print(f"\nProblem 3(a) - {name}")

      print("MLP outside data region:")
      print("Minimum output:", far_mlp.min())
      print("Maximum output:", far_mlp.max())

      print("SMO outside data region:")
      print("Minimum decision value:", far_smo.min())
      print("Maximum decision value:", far_smo.max())

      print("Number of support vectors:", np.sum(sv))
      print("SMO margin:", smo_model["margin"])

  fig.suptitle(
      "Problem 3(a) - Far from the Data",
      fontsize=18
  )

  fig.tight_layout()

  fig.savefig(
      "Problem3a_Far_From_Data.png",
      dpi=200,
      bbox_inches="tight"
  )

  plt.close(fig)

  print("\nProblem 3(a) completed.")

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






  
      


  