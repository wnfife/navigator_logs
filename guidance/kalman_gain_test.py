import numpy as np
import cvxpy

rng = np.random.default_rng(1)

# input data
n    = 6
m    = 2
Pxxm = 4*np.eye(n)
Pxzm = rng.random((n,m))
Szzm = rng.random((m,m))
Pzzm = Szzm @ (2*np.eye(m)) @ Szzm.T

#------------------------
# Analytical Kalman gain
#------------------------
K = Pxzm @ np.linalg.inv(Pzzm)

#------------------------
# Numerical Kalman gain
#------------------------
K_cvx = cvxpy.Variable((n, m), "Kalman Gain")
t1 = np.trace(Pxxm)
t2 = cvxpy.trace(K_cvx @ Pxzm.T)
t3 = cvxpy.square(cvxpy.norm(K_cvx @ Szzm, 'fro'))

obj = cvxpy.Minimize( t1 - t2 + t3 )
prob = cvxpy.Problem(obj)
prob.solve(solver=cvxpy.MOSEK,
           verbose=True)