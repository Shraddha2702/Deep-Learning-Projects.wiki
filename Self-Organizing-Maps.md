A self-organizing map (SOM) or self-organizing feature map (SOFM) is a type of artificial neural network (ANN) that is trained using unsupervised learning to produce a low-dimensional (typically two-dimensional), discretized representation of the input space of the training samples, called a map, and is therefore a method to do dimensionality reduction. Self-organizing maps differ from other artificial neural networks as they apply competitive learning as opposed to error-correction learning (such as back propagation with gradient descent), and in the sense that they use a neighborhood function to preserve the topological properties of the input space.   
   
![SOM](https://github.com/Shraddha2702/Deep-Learning-Projects/blob/master/Deep%20Learning%20A-Z/Volume%202%20-%20Unsupervised%20Deep%20Learning/Part%204%20-%20Self%20Organizing%20Maps%20(SOM)/Images/som.gif)   

The goal of learning in the self-organizing map is to cause different parts of the network to respond similarly to certain input patterns. This is partly motivated by how visual, auditory or other sensory information is handled in separate parts of the cerebral cortex in the human brain.The weights of the neurons are initialized either to small random values or sampled evenly from the subspace spanned by the two largest principal component eigenvectors. With the latter alternative, learning is much faster because the initial weights already give a good approximation of SOM weights.   
   
**Project on Investigation Fraud**
### Code   
**Feature Scaling**   
`from sklearn.preprocessing import MinMaxScaler`   
`sc = MinMaxScaler(feature_range = (0, 1))`   
`X = sc.fit_transform(X)`   
   
**Training the SOM**   
`from minisom import MiniSom`   
`som = MiniSom(x = 10, y = 10, input_len = 15, sigma = 1.0, learning_rate = 0.5)`   
`som.random_weights_init(X)`   
`som.train_random(data = X, num_iteration = 100)`   
   
**Visualizing the results**   
`from pylab import bone, pcolor, colorbar, plot, show`   
`bone()`   
`pcolor(som.distance_map().T)`   
`colorbar()`   
`markers = ['o', 's']`   
`colors = ['r', 'g']`   
`for i, x in enumerate(X):`    
    `w = som.winner(x)`   
    `plot(w[0] + 0.5,`
         `w[1] + 0.5,` 
         `markers[y[i]],`   
         `markeredgecolor = colors[y[i]],`   
         `markerfacecolor = 'None',`   
         `markersize = 10,`   
         `markeredgewidth = 2)`   
`show()`   
   
**Finding the frauds**   
`mappings = som.win_map(X)`   
`frauds = np.concatenate((mappings[(8,1)], mappings[(6,8)]), axis = 0)`   
`frauds = sc.inverse_transform(frauds)`   
   
### Output   
   
Output Graph   

![graph](https://github.com/Shraddha2702/Deep-Learning-Projects/blob/master/Deep%20Learning%20A-Z/Volume%202%20-%20Unsupervised%20Deep%20Learning/Part%204%20-%20Self%20Organizing%20Maps%20(SOM)/Images/plottedgraph.png)
   
Epochs and Accuracy = 0.9971 ! 
   
![acc](https://github.com/Shraddha2702/Deep-Learning-Projects/blob/master/Deep%20Learning%20A-Z/Volume%202%20-%20Unsupervised%20Deep%20Learning/Part%204%20-%20Self%20Organizing%20Maps%20(SOM)/Images/somimage.png)