import numpy as np

class L_BFGS:

    def __init__(
                 self, parameters,
                 forward, lr=1.0, c1=1e-4, c2 =0.9,
                 gamma_k = 1.0, history_size=15, max_linesearch=20, tolerance_grad=1e-6
    ):

        if lr <= 0:
            raise ValueError("Learning rate must be positive.")

        if not (0 < c1 < c2 < 1):
            raise ValueError("Strong Wolfe requires 0 < c1 < c2 < 1.")

        if gamma_k <= 0:
            raise ValueError("gamma_k must be positive.")

        if history_size < 1:
            raise ValueError("history_size must be positive.")

        if max_linesearch < 1:
            raise ValueError("max_linesearch must be positive.")

        self.parameters = list(parameters)

        self.forward = forward
        self.c1 = c1; self.c2 = c2

        self.lr = lr
        self.gamma_k = gamma_k
        self.history_size = history_size
        self.max_linesearch = max_linesearch
        self.tolerance_grad = tolerance_grad

        # L-BFGS history
        self.s_history = []; self.y_history = []

    def zero_grad(self):
        for p in self.parameters:
            p.grad = np.zeros_like(p.data)

    def evaluate_trial(self, alpha, direction, x_old):

        for i, p in enumerate(self.parameters):
            p.data = x_old[i] + alpha * direction[i]

        self.zero_grad()

        loss = self.forward(); loss.backward()

        dphi = 0.0

        for i, p in enumerate(self.parameters):
            dphi += np.sum(p.grad * direction[i])

        return float(loss.data), dphi

    def evaluate_loss(self, alpha, direction, x_old):

        for i, p in enumerate(self.parameters):
            p.data = x_old[i] + alpha * direction[i]

        loss = self.forward()

        return float(loss.data)

    def linesearch(self, direction, x_old):

        dphi_0 = 0.0
        for i in range(len(self.parameters)):
            dphi_0 += (direction[i] * self.parameters[i].grad).sum()

        if dphi_0 >= 0:
            print("P is not a descent direction")
            return None

        a = self.lr
        a_pre = 0; phi_a_pre_value  = self.current_loss

        for j in range(self.max_linesearch):

            phi_a_value, dphi_a = self.evaluate_trial(a, direction, x_old)

            if (phi_a_value > self.current_loss + self.c1 * a * dphi_0) or (j > 0 and phi_a_value >= phi_a_pre_value ):
                a_low = a_pre; a_high = a
                return self.zoom(a_low, a_high, dphi_0, direction, x_old)

            # Strong Wolfe conditions are satisfied
            if abs(dphi_a) <= self.c2 * abs(dphi_0):
                return a

            if dphi_a >= 0:
                a_low = a; a_high = a_pre
                return self.zoom(a_low, a_high, dphi_0, direction, x_old)

            a_pre = a; a = a * 2.0
            phi_a_pre_value = phi_a_value

        return None

    def zoom(self, a_low, a_high, dphi_0, direction, x_old):

        for k in range(self.max_linesearch):

            a_middle = (a_low + a_high) / 2.0

            phi_middle_value, dphi_middle = self.evaluate_trial(a_middle, direction, x_old)

            # 2. Evaluate phi(a_low)
            phi_low_value = self.evaluate_loss(a_low, direction, x_old)

            # 3. Check Armijo condition
            if ((phi_middle_value > self.current_loss + self.c1 * a_middle * dphi_0) or
                    (phi_middle_value >= phi_low_value)):
                a_high = a_middle

            else:

                # 7. Strong curvature condition
                if abs(dphi_middle) <= self.c2 * abs(dphi_0):
                    return a_middle

                # 8. Update interval
                if dphi_middle * (a_high - a_low) >= 0:
                    a_high = a_low

                a_low = a_middle

        return None

    def step(self):

        self.zero_grad()

        loss = self.forward()
        loss.backward()

        self.current_loss = float(loss.data)

        grad_norm = np.sqrt(sum(np.sum(p.grad ** 2) for p in self.parameters))

        if grad_norm < self.tolerance_grad:
            return self.current_loss

        rho_history = [0.0] * len(self.s_history)
        alpha_history = [0.0] * len(self.s_history)

        q = [p.grad.copy() for p in self.parameters]

        for i in reversed(range(len(self.s_history))):

            sy = 0.0; sq = 0.0
            for j in range(len(q)):
                sy += (self.s_history[i][j] * self.y_history[i][j]).sum()
                sq += (self.s_history[i][j] * q[j]).sum()

            rho_history[i] = (1 / sy); alpha_history[i] = rho_history[i] * sq

            for j in range(len(q)):
                q[j]-= alpha_history[i] * self.y_history[i][j]

        gamma_k = self.gamma_k

        if self.s_history:
            s_last = self.s_history[-1]
            y_last = self.y_history[-1]

            sy = sum(np.sum(s * y) for s, y in zip(s_last, y_last))

            yy = sum(np.sum(y * y) for y in y_last)

            if yy > 0:
                gamma_k = sy / yy

        q = [gamma_k * qi for qi in q]

        for i in range(len(self.y_history)):

            yq = 0.0
            for j in range(len(self.parameters)):
                yq += (self.y_history[i][j] * q[j]).sum()

            beta = rho_history[i] * yq
            for j in range(len(q)):
                q[j] += (alpha_history[i] - beta) * self.s_history[i][j]

        direction = [-qi for qi in q]

        slope = sum(np.sum(p.grad * d) for p, d in zip(self.parameters, direction))

        if not np.isfinite(slope) or slope >= 0:
            self.s_history.clear(); self.y_history.clear()
            direction = [-p.grad.copy() for p in self.parameters]

        # Save current parameters and gradients
        x_old = [p.data.copy() for p in self.parameters]; g_old = [p.grad.copy() for p in self.parameters]

        # Strong Wolfe line search
        a = self.linesearch(direction, x_old)

        # Restore original parameters
        # (line search may have modified them)
        for i, p in enumerate(self.parameters):
            p.data = x_old[i].copy()

        if a is None:
            print("Line search failed.")
            self.zero_grad()
            for i, p in enumerate(self.parameters):
                p.grad = g_old[i].copy()
            return None

        # Update parameters
        s_new = [a * d for d in direction]

        for i, p in enumerate(self.parameters):
            p.data = x_old[i] + s_new[i]

        # Compute new loss and gradient
        self.zero_grad()

        loss_new = self.forward()
        loss_new.backward()

        g_new = [p.grad.copy() for p in self.parameters]

        self.current_loss = float(loss_new.data)

        # Compute gradient difference
        y_new = [g_new[i] - g_old[i] for i in range(len(self.parameters))]

        # Check curvature condition
        sy = 0.0

        for i in range(len(self.parameters)):
            sy += np.sum(s_new[i] * y_new[i])

        if np.isfinite(sy) and sy > 1e-12:

            # Save new history pair
            self.s_history.append([s.copy() for s in s_new]); self.y_history.append([y.copy() for y in y_new])

            # Limit history size
            if len(self.s_history) > self.history_size:
                self.s_history.pop(0); self.y_history.pop(0)

        return self.current_loss












