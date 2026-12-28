<div align="center">

# 🧠 The Line That Couldn't Settle

### Perceptron Convergence vs. Bayes Decision Boundary

*Two clouds of points. One straight line. No perfect answer.*

![Python](https://img.shields.io/badge/Python-3.9+-2a78d6?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-from%20scratch-eb6834?logo=numpy&logoColor=white)
![Tests](https://img.shields.io/badge/tests-5-2a78d6)
![Course](https://img.shields.io/badge/course-22CS73-52514e)

<img src="results/decision_boundaries.png" width="720" alt="Two overlapping clouds of points with the pocket and Bayes decision boundaries drawn between them">

</div>

## 📖 The story

In 1958, Frank Rosenblatt introduced the perceptron, a machine that learns by correcting its own mistakes. It comes with a famous promise: **if a straight line can separate two classes, the perceptron will find one.**

But what if no such line exists?

We gave it two Gaussian clouds that overlap in the middle and let it train for 100 epochs. It never settled.

## 🎭 Meet the contenders

| | Contender | Personality | How it works |
|:-:|---|---|---|
| 🏃 | **Standard perceptron** | Restless. Reacts to every mistake. | Uses whatever weights it holds at the end |
| 🎒 | **Pocket perceptron** | Just as restless, but keeps a souvenir. | Saves the best weights it has ever seen |
| 🔮 | **Bayes classifier** | Already knows the answer. | Calculates the ideal line from the true distributions |

## 🏆 The scoreboard

Tested on 2,000 unseen points, with seed 42:

| Rank | Contender | Test accuracy |
|:-:|---|:-:|
| 🥇 | Bayes classifier | **86.45%** |
| 🥈 | Pocket perceptron | **84.90%** |
| 🥉 | Standard perceptron | **83.75%** |

> **Why doesn't anyone score 100%?** The clouds overlap, so some points sit on the wrong side of any line. For these distributions, the best accuracy possible in theory is **86.86%**.

<details>
<summary>📝 Why these numbers differ from our activity report</summary>

<br>

The report used a different random draw. The ranking is the same in both.

| Classifier | This code | Activity report |
|---|:-:|:-:|
| Standard perceptron | 83.75% | 81.7% |
| Pocket perceptron | 84.90% | 86.1% |
| Bayes classifier | 86.45% | 86.2% |

</details>

## 💓 The heartbeat of a confused perceptron

<div align="center">
<img src="results/errors_per_epoch.png" width="680" alt="Line chart of mistakes per epoch, moving up and down for 100 epochs without reaching zero">
</div>

If the perceptron had converged, this line would drop to zero and stay there. Instead, it makes between **125 and 166 mistakes in every epoch**, because fixing one point breaks another.

## 🚀 Try it yourself

```bash
pip install -r requirements.txt
python main.py            # run the experiment
python main.py --seed 7   # try a different universe
streamlit run app.py      # open the interactive app
python -m pytest          # check that everything works
```

**🎮 Prefer to play?** Open `docs/index.html` in your browser. Press **Train** and watch the perceptron struggle, then drag the clouds apart and watch it finally find peace.

## ⚙️ Under the hood

```mermaid
flowchart LR
    A[🎲 Generate two<br/>Gaussian clouds] --> B[🏃 Train the<br/>perceptron]
    B -->|best weights so far| C[🎒 Pocket]
    A -->|known means and covariance| D[🔮 Bayes boundary]
    B --> E[🏆 Compare on<br/>unseen data]
    C --> E
    D --> E
```

The perceptron learns with a single rule, applied only when it gets a point wrong:

$$w_{new} = w_{old} + \alpha \, (y - \hat{y}) \, x$$

The Bayes boundary needs no training. With equal covariances and equal priors, it comes straight from the distributions:

$$w = \Sigma^{-1}(\mu_1 - \mu_0), \qquad b = -\tfrac{1}{2} \, w^T(\mu_0 + \mu_1)$$

<details>
<summary>🔬 Experiment settings</summary>

<br>

| Setting | Value |
|---|---|
| Class means | (-1, 0) and (1, 0) |
| Covariance (both classes) | [[1, 0.45], [0.45, 1]] |
| Training samples | 400 per class |
| Test samples | 1,000 per class |
| Learning rate | 0.05 |
| Epochs | 100 |

</details>

<details>
<summary>🗂️ Project map</summary>

```
main.py              runs the experiment
app.py               Streamlit app
src/data.py          creates the two clouds
src/perceptron.py    perceptron and pocket algorithm
src/bayes.py         Bayes boundary and theoretical accuracy
src/metrics.py       accuracy and confusion matrix
src/plots.py         figures
tests/               automated tests
results/             figures and metrics from seed 42
docs/index.html      interactive demo
```

</details>

## 💡 What we learned

1. **The convergence promise has a condition.** It only holds when a straight line can separate the classes.
2. **Remembering your best attempt helps.** The pocket algorithm gains accuracy by saving good weights, with the same training.
3. **Some errors can't be trained away.** The Bayes classifier shows where the limit is.
4. **A surprise:** because our weights start at zero, changing the learning rate doesn't change a single prediction. It only scales the weights.

## 👩‍💻 The team

**Bhumika Patil** · **Chaitanya Pawar** · **Jayalaxmi**

Guided by **Mrs. Amruta Prabhugouda**, Assistant Professor

Mini project for Neural Networks and Deep Learning (22CS73 / 22CSL78), VII semester, Department of Computer Science & Engineering, Sharnbasva University, Kalaburagi.

<details>
<summary>📚 References</summary>

<br>

1. F. Rosenblatt, "The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain," *Psychological Review*, 65(6), 386-408, 1958.
2. R. O. Duda, P. E. Hart, D. G. Stork, *Pattern Classification*, 2nd ed., Wiley, 2001.
3. C. M. Bishop, *Pattern Recognition and Machine Learning*, Springer, 2006.
4. S. Theodoridis, K. Koutroumbas, *Pattern Recognition*, 4th ed., Academic Press, 2009.

</details>

<div align="center">

*If your line never settles, check whether your data ever could.*

</div>
