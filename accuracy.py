import matplotlib.pyplot as plt

# Data
datasets = ['Train', 'Test']
num_images = [1002, 102]
accuracy = [None, 60.6]  # Accuracy for training is usually not directly evaluated here

# Create figure and axis
fig, ax1 = plt.subplots(figsize=(8,5))

# Plot number of images
color = 'tab:blue'
ax1.set_xlabel('Dataset')
ax1.set_ylabel('Number of Images', color=color)
ax1.plot(datasets, num_images, marker='o', color=color, label='Number of Images')
ax1.tick_params(axis='y', labelcolor=color)

# Create second y-axis for accuracy
ax2 = ax1.twinx()
color = 'tab:red'
ax2.set_ylabel('Accuracy (%)', color=color)
ax2.plot(datasets, accuracy, marker='s', linestyle='--', color=color, label='Accuracy')
ax2.tick_params(axis='y', labelcolor=color)

# Add title and grid
plt.title('Training vs Testing Images and Accuracy')
ax1.grid(True)
fig.tight_layout()

# Save the graph
plt.savefig('train_test_accuracy.png', dpi=300)

# Display the graph
plt.show()
