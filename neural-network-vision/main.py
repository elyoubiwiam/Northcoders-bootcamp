from data import generate_image_dataset

X, y = generate_image_dataset(samples_per_class=3)

print(X.shape)
print(y.shape)
print(y)
print(X[0].reshape(8, 8))
print(X[-1].reshape(8, 8))