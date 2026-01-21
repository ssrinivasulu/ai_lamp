import numpy as np

# A 1-dimensional array with 12 elements
arr = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])

# Reshape to a 2D array (4 rows, 3 columns)
newarr_2d = arr.reshape(4, 3)
print(f"2D Array:\n{newarr_2d}")

# Reshape to a 3D array (2 blocks, 2 rows, 3 columns)
newarr_3d = arr.reshape(2, 2, 3)
print(f"\n3D Array:\n{newarr_3d}")

# Use -1 for automatic dimension calculation
# Reshapes to 3 rows, NumPy calculates 4 columns (12 / 3 = 4)
newarr_auto = arr.reshape(3, -1)
print(f"\nAuto-dimension Array:\n{newarr_auto}")

# Flatten a multi-dimensional array back to 1D
# Passing -1 as the sole dimension automatically flattens
flattened_arr = newarr_3d.reshape(-1)
print(f"\nFlattened Array:\n{flattened_arr}")