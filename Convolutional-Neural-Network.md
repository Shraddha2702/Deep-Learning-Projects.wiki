# Convolutional Neural Networks for Image Recognition

### Steps to be performed :   
1) Convolution Operation Step
2) RELU Operation Step
3) Pooling Step
4) Flattening Step
5) Full Connection Step

### CODE SECTION
**Initialization of CNN**
`classifier = Sequential()`

**Convolution**
`classifier.add(Convolution2D(32,(3,3),padding = 'same',`
                             `input_shape = (64,64,3), activation = 'relu'))`

**MaxPooling**
`classifier.add(MaxPooling2D(pool_size = (2,2)))`

**Flattening**
`classifier.add(Flatten())`

**Full Connection**
`classifier.add(Dense(units = 128, activation = 'relu'))    
classifier.add(Dense(units = 1, activation = 'sigmoid'))`

**Compiling the CNN**
`classifier.compile(optimizer = 'adam', loss = 'binary_crossentropy',
                   metrics = ['accuracy'])`

### OUTPUTS

### COMPLETE CNN Steps 
![Summary](https://github.com/Shraddha2702/Deep-Learning-Projects/blob/master/Deep%20Learning%20A-Z/Volume%201%20-%20Supervised%20Deep%20Learning/Part%202%20-%20Convolutional%20Neural%20Networks%20(CNN)/Images/15.png "Complete CNN")   

### Epochs Being performed 
![Epochs](https://github.com/Shraddha2702/Deep-Learning-Projects/blob/master/Deep%20Learning%20A-Z/Volume%201%20-%20Supervised%20Deep%20Learning/Part%202%20-%20Convolutional%20Neural%20Networks%20(CNN)/Images/18.png "Epochs Performed")
