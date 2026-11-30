import os
import sys


from matplotlib.pylab import permutation
import numpy as np
import qutip as qt
from dataclasses import dataclass, field, asdict
from abc import ABC, abstractmethod
import matplotlib.pyplot as plt
import json

from enum import Enum
from scipy.special import eval_legendre
from itertools import combinations, chain
from math import comb

from utilities.save import json_converter
from utilities.inversion import invert,RegType

class IPCType(Enum):
    UNIFORM = 1
    NORMAL = 2




@dataclass(kw_only=True)
class RC(ABC):
    #Number of elements to exclude when proceessing data. 
    #Ie simulate data returns (data_size) elements and then conducts training/testing on (data_size-washout)    
    washout: int
    window_size: int = field(default=20, init=True)
    #Steps between the newest input a feature column has seen and the target it is trained on
    delay: int = 0

    #State variables
    is_trained: bool = field(default=False, init=False)

    # Data to be assigned later or given in subclasses
    dynamics_data: list = field(default_factory=list, init=False)
    predictions: np.ndarray | None = field(default=None, init=False)
    test_targets: np.ndarray | None = field(default=None, init=False)
    W: np.ndarray | None = field(default=None, init=False)
    #Per-degree summary of the per-target shuffle floors from the last evaluate_ipc_from_saved(shuffle_threshold=True)
    ipc_noise_floor: dict | None = field(default=None, init=False)

    
    def __post_init__(self):

        return

    def _align(self, features: np.ndarray, targets: np.ndarray, data_length: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Pair feature column i (newest input data[i + output_offset]) with target targets[i + output_offset + delay],
        dropping the washout columns and the final columns whose target runs past the end of the data.

        targets must be time-aligned with the input data: same length (last axis), targets[t] is the desired
        output at time t. Do not pre-trim targets for the window, washout or delay; that is done here.
        """
        targets = np.asarray(targets)
        if targets.shape[-1] != data_length:
            raise ValueError(
                f"targets must be time-aligned with data (same length): got {targets.shape[-1]} targets "
                f"for {data_length} data points. Do not pre-trim targets for window_size, washout or delay."
            )
        if features.shape[1] != data_length - self.output_offset:
            raise RuntimeError(
                f"simulate_data returned {features.shape[1]} columns for {data_length} data points, "
                f"expected {data_length - self.output_offset} (output_offset = {self.output_offset})"
            )

        features = features[:, self.washout:features.shape[1] - self.delay]
        targets = targets[..., self.output_offset + self.delay + self.washout:]
        return features, targets

    def train(self,data:np.ndarray,
              targets: np.ndarray | None = None,
              reg_type:RegType = RegType.RIDGE,
              save_dynamics:bool = False) -> np.ndarray:
        """
        Overarching method that will train the model with the data given and update the weight matrix

        targets must be time-aligned with data (same length, targets[t] is the desired output at time t).
        If no targets are given, the data itself is used, so the model learns to predict data[t + delay].
        delay is applied to explicit targets as well.
        """

        #If no explicit targets are given, assume they are the input data shifted by the delay given
        if targets is None:
            targets = data

        training_results, targets = self._align(
            self.simulate_data(data, is_train=True), targets, len(data)
        )

        #Different inverse calculations
        inverse_train = invert(
            data=training_results,
            inv_type=reg_type
        )

        self.W = targets @ inverse_train

        self.is_trained = True

        return self.W

    def test(self, test_data, test_targets=None) -> tuple[np.ndarray, float]:
        """
        Method to test the reservoir with the weight matrix calculated from self.train()
        method on given testing_data.

        test_targets follow the same time-aligned convention as train(); if omitted, test_data is used.
        This function does not handle plotting.
        """

        if self.W is None or not self.is_trained:
            raise ValueError("Weight matrix has yet to be calculated please run self.train() first")

        if test_targets is None:
            test_targets = test_data

        testing_results, self.test_targets = self._align(
            self.simulate_data(test_data, is_train=False), test_targets, len(test_data)
        )

        self.predictions = np.asarray(self.W @ testing_results)

        error = self._calc_nrmse(self.test_targets)

        return self.predictions, error


    
    @property
    def output_offset(self) -> int:
        """Index of the last input seen by the first column returned from simulate_data."""
        return 0

    @abstractmethod
    def simulate_data(self,data,is_train:bool,save_dynamics:bool=False) -> np.ndarray:
        """
        Abstract method that will contain the core logic for simulating the data into the reservoir.
        
        This is to be implimented in subclasses of the RC class.

        """
        pass

    #Method to plot predictions vs test targets and save to a directtory
    def plot(self, error,save_dir=None, save_fig=False, filename="prediction_plot.png"):
        """
        Plotting method that will plot and save self.testing_targets and self.predictions.
        By default these values are set by the self.train() method and will be changed if self.train()
        is called inbetween calls of this function.

        This method also handles saving of plot and of parameters into JSON file.
        """
        # Guard clause in case predictions haven't been generated yet
        if self.predictions is None:
            raise ValueError("No predictions found to plot. Run test() first.")

      
        x_values = np.arange(0, len(self.predictions))
        
        plt.figure(figsize=(10, 4))
        
        plt.plot(x_values, self.predictions, "-o",markersize=2, color="orange", label="Predictions")

        
        if self.test_targets is not None:
            plt.plot(x_values, self.test_targets, "-o",color="black",markersize =2, lw=2, label="Targets")
        else:
            raise ValueError("test_targets is None and cannot be plotted")
        
        plt.legend()
        plt.title(f"Predictions vs Targets (NRMSE:{error:.4f})")
        plt.xlabel("Time")
        plt.ylabel("Amplitude")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
       
        if save_fig:
            
            if save_dir is None:
                save_dir = os.getcwd()
                
            # Ensure the target directory actually exists to prevent OsErrors
            os.makedirs(save_dir, exist_ok=True)

            with open(os.path.join(save_dir, "parameters.json"), "w") as f:
                json.dump(asdict(self), f, indent=4, default=json_converter)
            
            full_path = os.path.join(save_dir, filename)
            plt.savefig(full_path)

        plt.close()

    #Method to calculate nrmse between targets and self.predictions
    def _calc_nrmse(self,targets) -> float: 
        """
        Calculates the Normalized Root Mean Squared Error.
        Forces inputs to 1D to prevent broadcasting errors.
        """
        # 1. Force to 1D arrays and ensure float type
        preds = np.asarray(self.predictions).ravel()
        targs = np.asarray(targets).ravel()
        
        # 2. Handle NaNs if they exist
        mask = ~np.isnan(preds) & ~np.isnan(targs)
        preds = preds[mask]
        targs = targs[mask]

        if targs.size == 0:
            return np.nan 
        
        # 3. Calculate RMSE
        # Formula: sqrt(mean((y_hat - y)^2))
        rmse = np.sqrt(np.mean((preds - targs)**2))
        
        # 4. Normalize by the standard deviation of the targets
        target_std = np.std(targs)

        # Prevent division by zero if targets are constant
        if target_std == 0 or np.isnan(target_std):
            return np.nan 
    
        return rmse / target_std

    def evaluate_IPC(self, 
                    data_size: int = 5000, 
                    d_max: int = 4,
                    tau_max: int = 10,
                    threshold: float = 1e-3) -> tuple[float, dict]:

        def find_permutations(n, target, current_path=None):
            """Ordered compositions of target into n positive integers."""
            if current_path is None:
                current_path = []
            if len(current_path) == n - 1:
                if target >= 1:
                    yield current_path + [target]
                return
            for i in range(1, target - (n - 1 - len(current_path)) + 1):
                yield from find_permutations(n, target - i, current_path + [i])

        def eval_legendre_norm(degree, x):
            """Evaluates the orthonormal Legendre polynomial P_n(x) with unit variance."""
            norm_factor = np.sqrt(2 * degree + 1)
            return norm_factor * eval_legendre(degree, x)

        rng = np.random.default_rng()
        u = rng.uniform(-1.0, 1.0, size=data_size)

        #Simulate raw data into reservoir
        print(f"Simulating {data_size} data points into the reservoir...")
        raw = self.simulate_data(u, is_train=False)


        clean_data = np.asarray(raw)[:, self.washout:]  # (K, T_eff)
        X = clean_data.T                                # (T_eff, K)
        T_eff, K = X.shape

        # Adaptive noise floor threshold — scales with K/T_eff
        noise_floor = K / T_eff
        effective_threshold = max(threshold, 3 * noise_floor)

        # Input index of the last sample seen by the first post-washout output
        start = self.output_offset + self.washout
        if start < tau_max:
            raise ValueError(
                f"washout + output_offset ({start}) must be >= tau_max ({tau_max}) to build lagged targets"
            )
        max_delay = tau_max
        targets, degree_groups = [], []

        #Structure is [capacities], max_capacity,  total_num_capacities, num_successful_capacities
        capacity_dict = {D: [[], 0.0,0,0] for D in range(1, d_max + 1)}
        for D in range(1, d_max + 1):
            num_capacities = 0
            print(f"Calculating target functions for degree {D}")
            for n_poly in range(1, D + 1):
                # Ordered degree assignments summing to D
                deg_permutations = list(find_permutations(n_poly, D))
                # DISTINCT time lags only — no same-lag products
                delays_list = list(combinations(range(1,max_delay + 1), n_poly))

                for perm in deg_permutations:
                    for delay_tuple in delays_list:
                        z = np.ones(T_eff)
                        for d, tau in zip(perm, delay_tuple):
                            u_lag = u[start - tau : start - tau + T_eff]
                            z *= eval_legendre_norm(d, u_lag)
                        targets.append(z)
                        degree_groups.append(D)
                        num_capacities += 1
            capacity_dict[D][2] = num_capacities

        Z = np.column_stack(targets)  # (T_eff, N)

        # One joint regression — correctly bounds total IPC ≤ K

        W_opt = invert(X) @ Z  # (K, N)
        Z_hat = X @ W_opt      # (T_eff, N)

        
        for i, D in enumerate(degree_groups):
            var_z = np.var(targets[i])
            if var_z == 0:
                continue
            mse = np.mean((Z_hat[:, i] - targets[i]) ** 2)
            c_i = max(0.0, 1.0 - mse / var_z)
            if c_i >= effective_threshold:
                #Count the number of successful capacites for each degree
                capacity_dict[D][3] += 1
                capacity_dict[D][0].append(c_i)

        total_cap = 0
        for (key,value) in capacity_dict.items():
            print(f"Calculating capacities for degree {key}")
            value[1] = max(value[0],default=0.0)
            total_cap += np.sum(value[0])
        

        return float(total_cap), capacity_dict

    @staticmethod
    def save_ipc_targets(file_path: str,
                         data_size: int = 5000,
                         d_max: int = 5,
                         tau_max: int = 100,
                         seed: int = 0,
                         shuffle_seed: int | None = None) -> str:
        """
        Precompute everything evaluate_IPC needs to build its target functions and save it to a .npz file.

        The target values themselves are not stored: for tau_max=100, d_max=5 there are ~92M targets, so storing
        each one as a length-T series would take terabytes. Instead this saves the recipe, which is all a target is:
            u                 : the random input sequence (uniform on [-1, 1]) that the reservoir is driven with
            legendre          : (d_max, data_size) table, legendre[d-1, t] = normalized P_d(u[t])
            delays_n{n}       : (C(tau_max, n), n) every set of n distinct delays in 1..tau_max, sorted
            perms_D{D}_n{n}   : (num_perms, n) every ordered way to split degree D across n delays
            shuffle_seed      : seed for evaluate_ipc_from_saved(shuffle_threshold=True, n_shuffles=N), so every
                                reservoir scored against this file gets the same random shuffles
        Target (D, perm, delays) = prod_j legendre[perm[j]-1, t - delays[j]], enumerated in the same order as
        evaluate_IPC. Load it with evaluate_ipc_from_saved.

        The shuffle noise floors are not stored here: they depend on the reservoir's feature matrix, so they are
        computed when a reservoir is evaluated (see floors_path in evaluate_ipc_from_saved).

        This method does not use any reservoir, so call it on the class: RC.save_ipc_targets(...)
        """
        if tau_max > np.iinfo(np.uint16).max:
            raise ValueError(f"tau_max must be <= {np.iinfo(np.uint16).max}, got {tau_max}")
        delay_dtype = np.uint8 if tau_max <= np.iinfo(np.uint8).max else np.uint16

        rng = np.random.default_rng(seed)
        u = rng.uniform(-1.0, 1.0, size=data_size)

        arrays = {
            "u": u,
            "legendre": np.stack([_legendre_norm(d, u) for d in range(1, d_max + 1)]),
            "data_size": np.int64(data_size),
            "d_max": np.int64(d_max),
            "tau_max": np.int64(tau_max),
            "seed": np.int64(seed),
            "shuffle_seed": np.int64(seed + 1 if shuffle_seed is None else shuffle_seed),
        }

        # Delay sets only depend on n (number of factors), so store each once and reuse it for every degree
        num_targets = 0
        for n in range(1, d_max + 1):
            count = comb(tau_max, n)
            print(f"Building {count} delay sets with {n} distinct delays...")
            flat = np.fromiter(chain.from_iterable(combinations(range(1, tau_max + 1), n)),
                               dtype=delay_dtype, count=count * n)
            arrays[f"delays_n{n}"] = flat.reshape(count, n)

        for D in range(1, d_max + 1):
            num_D = 0
            for n in range(1, D + 1):
                perms = np.array(list(_ipc_compositions(n, D)), dtype=np.uint8).reshape(-1, n)
                arrays[f"perms_D{D}_n{n}"] = perms
                num_D += len(perms) * len(arrays[f"delays_n{n}"])
            print(f"Degree {D}: {num_D} target functions")
            num_targets += num_D

        directory = os.path.dirname(os.path.abspath(file_path))
        os.makedirs(directory, exist_ok=True)
        np.savez(file_path, **arrays)
        if not file_path.endswith(".npz"):
            file_path += ".npz"   # np.savez appends the extension
        print(f"Saved recipes for {num_targets} target functions to {file_path}")
        return file_path

    def evaluate_ipc_from_saved(self,
                                file_path: str,
                                d_max: int | None = None,
                                tau_max: int | None = None,
                                threshold: float = 1e-3,
                                chunk_size: int = 4096,
                                shuffle_threshold: bool = False,
                                n_shuffles: int | None = None,
                                floors_path: str | None = None,
                                shuffle_mode: str = "threshold") -> tuple[float, dict]:
        """
        Same result as evaluate_IPC, but driven by the input sequence and target recipes saved by save_ipc_targets.

        The reservoir is simulated once on the saved u. Targets are then built in chunks from the saved Legendre
        table and scored against the least-squares (pinv) fit, so memory stays bounded no matter how many there are.
        d_max / tau_max may be smaller than the saved values to evaluate a subset (None = use the saved values).
        Returns (total_capacity, capacity_dict) in the same format as evaluate_IPC, so plot_ipc_by_degree works.

        Noise floor:
            shuffle_threshold=False: capacities below max(threshold, 3 * K / T_eff) are dropped (same as evaluate_IPC).
            shuffle_threshold=True : every target gets its own floor, the average capacity of that same target after
                shuffling it in time (which destroys any relation to the input). How the floor is used:
                    shuffle_mode="threshold": keep c if c >= max(threshold, floor)  (keeps ~half of pure noise)
                    shuffle_mode="subtract" : keep c - floor if c - floor > threshold (removes the chance capacity
                                              every target picks up, ~rank/T_eff, before summing)
                Either way self.ipc_noise_floor[D]["unbiased_sum"] is sum(c - floor) over ALL degree-D targets,
                negatives included: an estimate of the true degree-D capacity with the chance part removed on average.
                    n_shuffles=None : exact average over all possible shuffles, in closed form (no extra cost)
                    n_shuffles=N    : average over N random shuffles of each target (N times slower; seeded by the
                                      file's shuffle_seed). Agrees with the exact value up to sampling noise.
                Per-degree summaries of the floors are stored on the reservoir as self.ipc_noise_floor.
                floors_path: if given, the per-target floors are saved there (.npz, float32, one array per degree in
                target order). They depend on the reservoir, so they are saved per reservoir, not in the targets file.
            Note: a target's average shuffled capacity is ~rank/T_eff, and roughly half of pure-noise targets score
            above their own average, so with millions of targets this floor lets a lot of chance capacity through.
        """

        with np.load(file_path) as saved:
            saved_d_max = int(saved["d_max"])
            saved_tau_max = int(saved["tau_max"])
            d_max = saved_d_max if d_max is None else d_max
            tau_max = saved_tau_max if tau_max is None else tau_max
            if d_max > saved_d_max or tau_max > saved_tau_max:
                raise ValueError(
                    f"Requested d_max={d_max}, tau_max={tau_max} but {file_path} only holds "
                    f"d_max={saved_d_max}, tau_max={saved_tau_max}"
                )

            u = saved["u"]
            legendre = saved["legendre"]

            print(f"Simulating {len(u)} data points into the reservoir...")
            raw = np.asarray(self.simulate_data(u, is_train=False))
            X = raw[:, self.washout:].T                     # (T_eff, K)
            T_eff, K = X.shape

            noise_floor = K / T_eff
            effective_threshold = max(threshold, 3 * noise_floor)

            start = self.output_offset + self.washout
            if start < tau_max:
                raise ValueError(
                    f"washout + output_offset ({start}) must be >= tau_max ({tau_max}) to build lagged targets"
                )
            if start + T_eff != len(u):
                raise RuntimeError(
                    f"simulate_data returned {raw.shape[1]} columns for {len(u)} inputs, "
                    f"expected {len(u) - self.output_offset} (output_offset = {self.output_offset})"
                )

            # lagged[d, tau] = normalized P_d(u) delayed by tau and aligned with the rows of X (row 0 of lagged[0] is unused)
            lagged = np.zeros((d_max + 1, tau_max + 1, T_eff))
            for d in range(1, d_max + 1):
                for tau in range(1, tau_max + 1):
                    lagged[d, tau] = legendre[d - 1, start - tau: start - tau + T_eff]

            # Orthonormal basis of X's column space. The least-squares fit of a target z is its projection onto
            # this basis, so mse = (|z|^2 - |U^T z|^2) / T_eff with no need to form the prediction.
            # Directions with singular values below numpy's matrix_rank tolerance are numerical noise and dropped
            # (np.linalg.pinv's default 1e-15 cutoff keeps them, which can make evaluate_IPC unstable when the
            # features are nearly degenerate; otherwise the two give the same capacities).
            U, s, _ = np.linalg.svd(X, full_matrices=False)
            tol = s.max(initial=0.0) * max(X.shape) * np.finfo(X.dtype).eps
            U = U[:, s > tol]
            print(f"Feature matrix rank {U.shape[1]} of {K} features")

            def score(z):
                """Capacity of each row of z (targets x time); 0 for constant targets."""
                sum_sq = np.einsum("ij,ij->i", z, z)
                mean = z.mean(axis=1)
                var_z = sum_sq / T_eff - mean ** 2
                proj = z @ U
                proj_sq = np.einsum("ij,ij->i", proj, proj)
                mse = np.maximum(sum_sq - proj_sq, 0.0) / T_eff
                c = np.zeros(len(z))
                valid = var_z > 0
                c[valid] = np.maximum(0.0, 1.0 - mse[valid] / var_z[valid])
                return c

            def build(perm, block, out):
                """Fill out[i] with the target for degree split perm and delay set block[i]."""
                np.copyto(out, lagged[perm[0], block[:, 0]])
                for j in range(1, len(perm)):
                    out *= lagged[perm[j], block[:, j]]
                return out

            # Delay sets and degree splits for each (D, n), restricted to the requested tau_max
            groups = {}
            for D in range(1, d_max + 1):
                for n in range(1, D + 1):
                    delays = saved[f"delays_n{n}"]
                    if tau_max < saved_tau_max:
                        # Rows are sorted within each delay set, so the last column is the largest delay.
                        # Filtering keeps evaluate_IPC's lexicographic order.
                        delays = delays[delays[:, -1] <= tau_max]
                    groups[D, n] = (saved[f"perms_D{D}_n{n}"], delays)

            rank = U.shape[1]
            ones_proj = U.T @ np.ones(T_eff)
            ones_sq = float(ones_proj @ ones_proj)   # |U^T 1|^2, how much of the constant lies in the feature space

            def exact_shuffle_floor(z):
                """
                Average capacity of each row of z over all T_eff! time shuffles, in closed form.
                Under a uniformly random permutation, E[pi(z) pi(z)^T] = a*I + b*11^T with
                b = (T mu^2 - m) / (T - 1), a = m - b  (m = mean of z^2, mu = mean of z), so
                E|U^T pi(z)|^2 = a * rank + b * |U^T 1|^2. Shuffling keeps |z|^2 and var(z), which gives E[capacity].
                """
                sum_sq = np.einsum("ij,ij->i", z, z)
                mu = z.mean(axis=1)
                m = sum_sq / T_eff
                var_z = m - mu ** 2
                b = (T_eff * mu ** 2 - m) / (T_eff - 1)
                expected_proj_sq = (m - b) * rank + b * ones_sq
                floor = np.zeros(len(z))
                valid = var_z > 0
                floor[valid] = np.maximum(0.0, 1.0 - (sum_sq[valid] - expected_proj_sq[valid]) / T_eff / var_z[valid])
                return floor

            if shuffle_threshold:
                shuffle_seed = int(saved["shuffle_seed"]) if "shuffle_seed" in saved else int(saved["seed"]) + 1
                rng = np.random.default_rng(shuffle_seed)
                if shuffle_mode not in ("threshold", "subtract"):
                    raise ValueError(f"shuffle_mode must be 'threshold' or 'subtract', got {shuffle_mode!r}")
                method = "exact" if n_shuffles is None else f"{n_shuffles} shuffles per target"
                print(f"Noise floor: each target's own average shuffled capacity ({method}), mode = {shuffle_mode}")
                self.ipc_noise_floor = {}
            saved_floors = {}

            capacity_dict = {D: [[], 0.0, 0, 0] for D in range(1, d_max + 1)}
            Z = np.empty((chunk_size, T_eff))
            for D in range(1, d_max + 1):
                print(f"Calculating capacities for degree {D}")
                floors_D = []
                unbiased_D = 0.0
                for n in range(1, D + 1):
                    perms, delays = groups[D, n]
                    capacity_dict[D][2] += len(perms) * len(delays)

                    for perm in perms:
                        for lo in range(0, len(delays), chunk_size):
                            block = delays[lo:lo + chunk_size]
                            z = build(perm, block, Z[:len(block)])
                            c = score(z)

                            if shuffle_threshold:
                                if n_shuffles is None:
                                    floor = exact_shuffle_floor(z)
                                else:
                                    floor = np.zeros(len(block))
                                    for _ in range(n_shuffles):
                                        floor += score(rng.permuted(z, axis=1))   # each row shuffled independently
                                    floor /= n_shuffles
                                floors_D.append(floor.astype(np.float32))
                                nonconstant = c > 0
                                unbiased_D += float(np.sum((c - floor)[nonconstant]))
                                if shuffle_mode == "subtract":
                                    corrected = c - floor
                                    kept = corrected[(corrected > threshold) & nonconstant]
                                else:
                                    kept = c[(c >= np.maximum(threshold, floor)) & nonconstant]
                            else:
                                # Constant targets score 0 and are never counted (matches evaluate_IPC)
                                kept = c[(c >= effective_threshold) & (c > 0)]
                            capacity_dict[D][3] += len(kept)
                            capacity_dict[D][0].extend(kept.tolist())

                if shuffle_threshold:
                    floors_D = np.concatenate(floors_D) if floors_D else np.zeros(0, dtype=np.float32)
                    self.ipc_noise_floor[D] = {
                        "method": method,
                        "mode": shuffle_mode,
                        "mean_floor": float(floors_D.mean()) if floors_D.size else 0.0,
                        "min_floor": float(floors_D.min()) if floors_D.size else 0.0,
                        "max_floor": float(floors_D.max()) if floors_D.size else 0.0,
                        "unbiased_sum": unbiased_D,
                    }
                    print(f"  degree {D} per-target floors: mean {self.ipc_noise_floor[D]['mean_floor']:.5f}, "
                          f"range [{self.ipc_noise_floor[D]['min_floor']:.5f}, {self.ipc_noise_floor[D]['max_floor']:.5f}], "
                          f"sum(c - floor) over all targets {unbiased_D:.3f}")
                    if floors_path is not None:
                        saved_floors[f"floors_D{D}"] = floors_D

        if shuffle_threshold and floors_path is not None:
            # Per-target floors in the same order as the targets (degree D, then n, perm, delay set)
            directory = os.path.dirname(os.path.abspath(floors_path))
            os.makedirs(directory, exist_ok=True)
            np.savez(floors_path, d_max=np.int64(d_max), tau_max=np.int64(tau_max), rank=np.int64(rank),
                     T_eff=np.int64(T_eff), targets_file=np.array(os.path.abspath(file_path)), **saved_floors)
            print(f"Saved per-target shuffle floors to {floors_path}")

        total_cap = 0.0
        for value in capacity_dict.values():
            value[1] = max(value[0], default=0.0)
            total_cap += float(np.sum(value[0]))

        return total_cap, capacity_dict


#Helper functions
def _ipc_compositions(n, target, current_path=None):
    """Ordered compositions of target into n positive integers (same order as evaluate_IPC's find_permutations)."""
    if current_path is None:
        current_path = []
    if len(current_path) == n - 1:
        if target >= 1:
            yield current_path + [target]
        return
    for i in range(1, target - (n - 1 - len(current_path)) + 1):
        yield from _ipc_compositions(n, target - i, current_path + [i])


def _legendre_norm(degree, x):
    """Orthonormal Legendre polynomial P_n(x) with unit variance for x uniform on [-1, 1]."""
    return np.sqrt(2 * degree + 1) * eval_legendre(degree, x)


def plot_ipc_by_degree(capacity_dict, 
                       total_capacity:float=0.0, 
                       figsize=(10, 4.5), 
                       save_path=None):
    """
    Plots IPC breakdown grouped by degree D = sum(degrees), showing absolute capacity
    and fractional contribution per degree similar to Dambre et al. (2012).
    A second figure shows the average capacity per successful target function and the max
    capacity of any single target function for each degree, along with the fraction of
    target functions that passed the threshold.

    Parameters:
        capacity_dict (dict): Dictionary from RC.ipc mapping
                              D -> ([C_i, ...], max C_i, total_num_capacities, num_successful_capacities).
        total_capacity (float, optional): Sum of all capacities. Calculated if None.
        figsize (tuple): Dimensions of the figure.
        save_path (str, optional): File path to save the plot. The per-target figure
                                   is saved with a "_per_target" suffix.
    """

    # 1. Sum, average, and max of individual capacities within each degree D
    degrees = sorted(capacity_dict.keys())
    capacities_list, avg_list, max_list, num_total_list, num_success_list = [], [], [], [], []
    for D in degrees:
        caps, max_cap, num_total, num_success = capacity_dict[D]
        capacities_list.append(float(np.sum(caps)))
        # Average over the successful capacities (those above threshold)
        avg_list.append(float(np.sum(caps)) / num_success if num_success > 0 else 0.0)
        max_list.append(float(max_cap))
        num_total_list.append(num_total)
        num_success_list.append(num_success)
    capacities_list = np.array(capacities_list)
    avg_list = np.array(avg_list)
    max_list = np.array(max_list)
    num_total_list = np.array(num_total_list)
    num_success_list = np.array(num_success_list)
    kept_pct = np.divide(100.0 * num_success_list, num_total_list,
                         out=np.zeros(len(degrees)), where=num_total_list > 0)

    # 2. Fraction of total capacity per degree
    if total_capacity is 0.0:
        total_capacity = float(np.sum(capacities_list))
    fractions = capacities_list / total_capacity if total_capacity > 0 else np.zeros_like(capacities_list)
    labels = [f"Deg {D}" for D in degrees]

    # 3. Create two-panel plot (Absolute & Fractional)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(degrees)))

    # Panel 1: Absolute Capacity per Degree (C_D)
    bars1 = ax1.bar(labels, capacities_list, color=colors, edgecolor="black", alpha=0.85)
    ax1.set_ylabel("Absolute Capacity $C_D$", fontsize=11)
    ax1.set_title("Capacity per Degree $D$", fontsize=12, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    # Add numeric labels on top of absolute capacity bars
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 0.01 * max(capacities_list), 
                 f"{yval:.3f}", ha="center", va="bottom", fontsize=9)

    # Panel 2: Fraction of Total Capacity (C_D / C_total)
    bars2 = ax2.bar(labels, fractions * 100, color=colors, edgecolor="black", alpha=0.85)
    ax2.set_ylabel("Fraction of Total Capacity (%)", fontsize=11)
    ax2.set_title(f"Degree Contribution ($C_{{total}} = {total_capacity:.2f}$)", fontsize=12, fontweight="bold")
    ax2.set_ylim(0, 105)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    # Add percentage labels on top of fractional bars
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 1.5, 
                 f"{yval:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    # 4. Separate plot: average capacity per successful target vs. max single-target capacity
    def compact(n):
        """Shorten large counts, e.g. 177100 -> 177.1k."""
        return f"{n/1e6:.1f}M" if n >= 1e6 else f"{n/1e3:.1f}k" if n >= 1e4 else f"{n}"

    fig2, ax3 = plt.subplots(figsize=(max(figsize[0], 1.6 * len(degrees)), figsize[1] + 0.5))
    x = np.arange(len(degrees))
    width = 0.38

    bars_avg = ax3.bar(x - width/2, avg_list, width, label="Average per successful target", color=colors, edgecolor="black", alpha=0.85)
    bars_max = ax3.bar(x + width/2, max_list, width, label="Max single target", color=colors, edgecolor="black", alpha=0.85, hatch="//")
    ax3.set_xticks(x)
    # Tick labels show successful / total target functions and percentage kept per degree
    ax3.set_xticklabels([f"Deg {D}\n{compact(s)} / {compact(n)}\n{p:.1f}% kept"
                         for D, s, n, p in zip(degrees, num_success_list, num_total_list, kept_pct)],
                        fontsize=9, linespacing=1.4)
    ax3.set_xlabel("Successful / total target functions", fontsize=10, labelpad=8)
    ax3.set_ylabel("Capacity $C_i$", fontsize=11)
    ax3.set_title("Per-Target Capacity per Degree $D$", fontsize=12, fontweight="bold", pad=30)
    # Scale y-axis to the data (capped at 1) so small capacities stay readable
    y_top = max(float(np.max(max_list, initial=0.0)), 1e-3)
    ax3.set_ylim(0, min(1.1, 1.3 * y_top))
    ax3.grid(axis="y", linestyle="--", alpha=0.5)
    ax3.legend(fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)

    # Add numeric labels on top of per-target bars
    for bar in list(bars_avg) + list(bars_max):
        yval = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2.0, yval + 0.01 * y_top,
                 f"{yval:.3f}", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()

    if save_path:
        root, ext = os.path.splitext(save_path)
        fig2.savefig(f"{root}_per_target{ext}", dpi=300, bbox_inches="tight")




@dataclass(kw_only=True)
class RCClassification(RC):

    """
    This Class needs some work! 
    """

    classification_dim:int

    def __post_init__(self):
        if hasattr(super(), '__post_init__'):
            super().__post_init__()
    
    pass


@dataclass(kw_only=True)
class RCTimeSeries(RC):

    """
    This class for all intensive purposes is just RC but with a modified option of closed loop testing.
    """
    
    delay:int = 1



    def __post_init__(self):


        # self.training_targets = self.training_data[self.wash_out:]
        # self.training_target_length = len(self.training_targets)
        # self.training_data = self.training_data[:len(self.training_data)-self.window_size-self.delay]
        # CRITICAL: Pass the execution to the next class in the MRO chain!
        if hasattr(super(), '__post_init__'):
            super().__post_init__()

    def test(self, test_data, test_targets=None, open_loop: bool = True) -> tuple[np.ndarray, float]:
        """
        open_loop=True: every prediction is made from true test inputs (see RC.test).
        open_loop=False: autonomous one-step prediction, each prediction is fed back in as the next input.
        Closed loop predicts the input series itself, so it requires delay == 1 and no explicit test_targets.
        """
        if open_loop:
            return super().test(test_data, test_targets)

        if self.W is None or not self.is_trained:
            raise ValueError("Weight matrix has yet to be calculated please run self.train() first")
        if test_targets is not None:
            raise ValueError("Closed-loop prediction feeds predictions back as inputs, so test_targets must be None")
        if self.delay != 1:
            raise ValueError(f"Closed-loop prediction requires delay == 1, got delay = {self.delay}")

        test_data = np.asarray(test_data)
        #Index of the newest input seen by the first post-washout feature column
        start = self.output_offset + self.washout
        self.test_targets = test_data[start + 1:]

        history = test_data[:start + 1]
        preds = []
        for _ in range(len(self.test_targets)):
            #Newest column's features predict the next value
            prediction = self.W @ self.simulate_data(history, is_train=False)[:, -1]
            preds.append(prediction)
            history = np.append(history, prediction)[1:]   # np.append doesn't mutate in place

        self.predictions = np.array(preds)
        error = self._calc_nrmse(self.test_targets)
        return self.predictions, error



@dataclass(kw_only=True)
class LinearRegTimeSeries(RCTimeSeries):
    """
    Baseline with no reservoir: the features are the raw input window itself,
    so train() fits ordinary linear regression on the last window_size inputs.

    Uses the same windowing as QRC, so the two can be compared on identical data.
    """

    #Append a constant row so the fit has an intercept
    use_bias: bool = True

    @property
    def output_offset(self) -> int:
        #Column i comes from window u[i : i+window_size], so its last input is u[i+window_size-1]
        return self.window_size - 1

    
    def simulate_data(self, data, is_train: bool, save_dynamics: bool = False) -> np.ndarray:
        data = np.asarray(data, dtype=float)
        n_windows = len(data) - self.window_size + 1
        features = np.zeros((self.window_size, n_windows))

        #Fill each column with the raw window data to be used for linear regresion
        for i in range(n_windows):
            features[:, i] = data[i:i + self.window_size]

        #Add an optional bias to the features 
        if self.use_bias:
            features = np.vstack([features, np.ones(n_windows)])

        return features