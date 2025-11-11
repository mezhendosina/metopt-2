import numpy as np
import matplotlib.pyplot as plt
import time
from sympy import lambdify, diff, sympify, Abs
from sympy.abc import x

class PiyavskiiMethod:
    def __init__(self, f_str, a, b, eps, L=None):
        self.f_str = f_str
        self.a = a
        self.b = b
        self.eps = eps
        
        self.f_expr = sympify(f_str)
        self.f = lambdify(x, self.f_expr, 'numpy')
        
        self.L = L if L is not None and L > 0 else 1.0
        self.adaptive_L = (L is None or L <= 0)
        
        self.points = []
        self.values = []
        self.iterations = 0
        self.execution_time = 0

    def _update_lipschitz_constant(self):
        max_slope = 0
        if len(self.points) < 2:
            return
        
        for i in range(len(self.points)):
            for j in range(i + 1, len(self.points)):
                slope = abs(self.values[i] - self.values[j]) / (self.points[j] - self.points[i])
                if slope > max_slope:
                    max_slope = slope
        
        if max_slope > self.L:
            self.L = max_slope * 1.1

    def solve(self):
        start_time = time.time()

        self.points.extend([self.a, self.b])
        self.values.extend([self.f(self.a), self.f(self.b)])
        
        sorted_indices = np.argsort(self.points)
        self.points = np.array(self.points)[sorted_indices].tolist()
        self.values = np.array(self.values)[sorted_indices].tolist()

        if self.adaptive_L:
            self._update_lipschitz_constant()

        while True:
            self.iterations += 1

            characteristics = []
            for i in range(len(self.points) - 1):
                p_i, p_i_plus_1 = self.points[i], self.points[i+1]
                v_i, v_i_plus_1 = self.values[i], self.values[i+1]
                char = 0.5 * (v_i + v_i_plus_1) - 0.5 * self.L * (p_i_plus_1 - p_i)
                characteristics.append(char)

            min_char_index = np.argmin(characteristics)
            
            current_min_val = min(self.values)
            lower_bound_min = characteristics[min_char_index]
            
            if current_min_val - lower_bound_min <= self.eps:
                break

            p_m, p_m_plus_1 = self.points[min_char_index], self.points[min_char_index+1]
            v_m, v_m_plus_1 = self.values[min_char_index], self.values[min_char_index+1]

            new_x = 0.5 * (p_m + p_m_plus_1) - (v_m_plus_1 - v_m) / (2 * self.L)
            new_y = self.f(new_x)

            self.points.append(new_x)
            self.values.append(new_y)
            
            sorted_indices = np.argsort(self.points)
            self.points = np.array(self.points)[sorted_indices].tolist()
            self.values = np.array(self.values)[sorted_indices].tolist()

            if self.adaptive_L:
                self._update_lipschitz_constant()
            
            if self.iterations > 5000:
                print("Warning: Maximum iterations reached.")
                break
        
        self.execution_time = time.time() - start_time
        min_y_index = np.argmin(self.values)
        min_x = self.points[min_y_index]
        min_y = self.values[min_y_index]

        return min_x, min_y

    def plot(self):
        x_orig = np.linspace(self.a, self.b, 400)
        y_orig = self.f(x_orig)

        plt.figure(figsize=(12, 8))
        plt.plot(x_orig, y_orig, 'b-', label=f'f(x) = {self.f_str}')
        
        plt.plot(self.points, self.values, 'ro', label='Evaluated Points')

        lower_bound_y = []
        for x_val in x_orig:
            support_values = [v - self.L * abs(x_val - p) for p, v in zip(self.points, self.values)]
            lower_bound_y.append(max(support_values))
        
        plt.plot(x_orig, np.array(lower_bound_y), 'g--', label='Lower Bound Polyline (Minorant)')

        min_y_index = np.argmin(self.values)
        min_x = self.points[min_y_index]
        min_y = self.values[min_y_index]
        plt.plot(min_x, min_y, 'y*', markersize=15, label=f'Found Minimum ({min_x:.4f}, {min_y:.4f})')

        plt.title('Piyavskii\'s Method for Global Optimization')
        plt.xlabel('x')
        plt.ylabel('f(x)')
        plt.legend()
        plt.grid(True)
        plt.show()

if __name__ == '__main__':
    test_functions = {
        '1': ("x**2", -10, 10),
        '2': ("sin(x)", -5, 5),
        '3': ("x * sin(x)", 0, 20),
        '4': ("x**4 - 10*x**2 + 2*x", -4, 4),
        '5': ("sin(10*x) + x", -2, 2),
        '6': ("x + sin(3.14159*x)", 0, 5),
    }

    print("Select a test function:")
    for key, (func_str, a, b) in test_functions.items():
        print(f"{key}: f(x) = {func_str} on [{a}, {b}]")
    print("c: Enter a custom function")

    choice = input("Your choice: ")

    if choice in test_functions:
        f_string, a_val, b_val = test_functions[choice]
    elif choice.lower() == 'c':
        f_string = input("Enter the function f(x) (e.g., x**2 + sin(10*x)): ")
        a_val = float(input("Enter the start of the interval a: "))
        b_val = float(input("Enter the end of the interval b: "))
    else:
        print("Invalid choice. Exiting.")
        exit()

    eps_val = float(input(f"Enter the precision eps (e.g., 0.01): "))
    L_input = input("Enter the Lipschitz constant L (optional, press Enter to use adaptive L): ")
    
    L_val = float(L_input) if L_input else None

    try:
        solver = PiyavskiiMethod(f_string, a_val, b_val, eps_val, L_val)
        min_x_approx, min_y_approx = solver.solve()
        
        print("\n--- Results ---")
        print(f"Function: f(x) = {f_string}")
        print(f"Interval: [{a_val}, {b_val}]")
        print(f"Precision: {eps_val}")
        print(f"Approximate minimum value: {min_y_approx:.6f}")
        print(f"Approximate argument of minimum: {min_x_approx:.6f}")
        print(f"Number of iterations: {solver.iterations}")
        print(f"Execution time: {solver.execution_time:.6f} seconds")
        if solver.adaptive_L:
            print(f"Final adaptive Lipschitz constant: {solver.L:.4f}")

        solver.plot()
    except Exception as e:
        print(f"An error occurred: {e}")