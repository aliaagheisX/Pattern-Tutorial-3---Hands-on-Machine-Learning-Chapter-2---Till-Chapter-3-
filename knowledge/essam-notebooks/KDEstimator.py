import numpy as np
from numpy.linalg import det, inv

class KDEstimator():
    def __init__(self, bump:str='Gauss', bandwidth:str='Silverman') -> None:
        # TODO 0: Set the hyperparameters from input
        self.bump = bump
        self.bandwidth = bandwidth
        
        # set during fit
        self.M, self.N = None, None         # number of observations and features in each
        self.x_train = None                 # store training data to use in inference
        self.h = None                       # the actual value of the bandwidth

        # validation
        assert bump in ['Gauss', 'Rect'], f"Only Gauss and Rect bumps are supported but you passed {bump} to KDEstimator"
        
        # TODO 1: Assert that bandwidth is either 'Silverman' or 'Scott' or an instance of int or float
        bandwidth_is_valid = bandwidth == 'Silverman' or bandwidth == 'Scott' or isinstance(bandwidth, (int, float))
        assert bandwidth_is_valid, f"bandwidth must be either 'Silverman' or 'Scott' or a number but you passed {bandwidth} to KDEstimator"
        
        
    def fit(self, x_train):
        # TODO 2: Set M and N and x_train
        self.M, self.N = x_train.shape[0], x_train.shape[1]
        self.x_train = x_train
        
        M, N = self.M, self.N               # to avoid corrupting eqns with self
        
        # TODO 3: compute avg_σ as defined earlier
        avg_σ = np.mean(np.std(x_train, axis=0))
        
        # TODO 4: Set self.h in case of both Silverman and Scott
        if self.bandwidth == 'Silverman':
            self.h = (4 / ((N + 2) * M)) ** (1/(N+4)) * avg_σ
        elif self.bandwidth =='Scott':
            self.h = M ** (-1 / (N + 4)) * avg_σ
        else:                           
            # it must be an int or float in this case so we use it directly
            self.h = self.bandwidth

        return self
    
    def g(self, x):
        if self.bump == 'Gauss':
            N = self.N
            π = np.pi
            # TODO 5: Implement the Gaussian bump and use einsum for vectorization
            scale = (2 * π)**(N/2)
            N = np.exp(-0.5 * np.einsum('ij,ij->i', x, x))
            return N/scale
        
        elif self.bump == 'Rect':
            # TODO 6: Implement the Rectangular bump
            return np.all((-1/2 <= x) & (x <= 1/2), axis=1).astype(int)
    
    def ϕ(self, x):
        h, N = self.h, self.N
        # TODO 7: Implement ϕ as defined earlier
        return 1/(h**N) * self.g(x/h)
    
    def P(self, x):
        scale = 1/(self.M)
        xₘ = self.x_train
        # TODO 8: Implement P as defined earlier; remember no for loops allowed for this file
        return scale * np.sum(self.ϕ(x - xₘ))   
    
    def transform(self, x_val):
        # TODO 9: Apply P to each row of (m,n) matrix x_val using np.apply_along_axis
        # if x_val is 1D apply P to x_val directly
        return np.apply_along_axis(self.P, 1, x_val) if x_val.ndim > 1 else self.P(x_val) 
    
    def fit_transform(self, x_data):
        # fit on x_data then transform
        return self.fit(x_data).transform(x_data)
    
    
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt

def plot_3d(x_data, *, densities, titles):
    # TODO 2: Find min and max of x1 and x2 (first two columns of x_data)
    x1_min, x1_max = x_data[:, 0].min(), x_data[:, 0].max()
    x2_min, x2_max = x_data[:, 1].min(), x_data[:, 1].max()
    
    # TODO 3: Generate 100 points between min and max values for each dimension
    x1 = np.linspace(x1_min, x1_max, 100)
    x2 = np.linspace(x2_min, x2_max, 100)
    
    # TODO 4: Form a meshgrid from x1 and x2
    x1, x2 = np.meshgrid(x1, x2)
    
    # convert the meshgrid into a (m, n) array to allow evaluation by the model
    x_plot = np.c_[x1.ravel(), x2.ravel()]
    
    # densities is a list of fitted kde instances.
    # TODO 5: Form a list of probabilities evaluated from x_plot by each kde instance using list comprehension
    z = [density.transform(x_plot) for density in densities]
    
    # put z in meshgrid shape as the plot function assumes that
    z = [probs.reshape(x1.shape) for probs in z]
    
    # Number of subplots
    num_subplots = len(titles)

    # Creating subplots
    plt.style.use('default')
    fig, axs = plt.subplots(1, num_subplots, figsize=(6 * num_subplots, 7), dpi=140, subplot_kw={'projection': '3d'})

    # for each density we want a plot
    for i, ax in enumerate(axs):
        # TODO 6: Plot z[i] with x1 and x2
        ax.plot_surface(x1, x2, z[i], cmap='viridis', alpha=0.8)
        
        # Set title and labels
        ax.set_title(titles[i])
        ax.set_xlabel('Feature X')
        ax.set_ylabel('Feature Y')
        ax.set_zlabel('Z-axis', labelpad=1)
        # turn off grid and z-axis ticks
        ax.grid(False)
        ax.set_zticks([])
        # turn off planes
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        # change view angle
        ax.view_init(elev=50, azim=130)

    # Show the plot
    plt.show()
    
    

def plot_scatter(x_data):
    plt.style.use("dark_background")
    plt.scatter(x_data[:, 0], x_data[:, 1], s=20, c='teal', marker='o', edgecolors='k')
    plt.title('Scatter Plot of Moon-shaped Data')
    plt.show()