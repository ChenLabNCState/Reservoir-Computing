import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np
import qutip as qt
from dataclasses import dataclass, field, asdict
from abc import ABC, abstractmethod
from classes.RC import RCTimeSeries,RCClassification,RC
from concurrent.futures import ProcessPoolExecutor
import multiprocessing


def _available_cpus() -> int:
    """CPUs this process may use (respects cluster/affinity limits, e.g. a SLURM job given 4 of 64 cores)."""
    if hasattr(os, "process_cpu_count"):          # Python 3.13+
        return os.process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):          # Linux
        return len(os.sched_getaffinity(0)) or 1
    return os.cpu_count() or 1


#Worker-side helpers for QRC._simulate_windows. They live at module level so worker processes can import them.
_worker_reservoir = None

def _init_window_worker(reservoir):
    global _worker_reservoir
    _worker_reservoir = reservoir

def _simulate_window_chunk(windows):
    return np.array([_worker_reservoir._simulate_window(w) for w in windows])

@dataclass(kw_only=True)
class QRC(RC):

    #Quantum specific things
    N: int   
    H_interaction: qt.Qobj
    collapse_ops: list[qt.Qobj]
    measurement_ops: list[qt.Qobj]
    initial_state: qt.Qobj
    

    #Optional parameters if a subspace is used
    H_base: qt.Qobj
    subspace_dim: int = field(default = 0,init=False)
    # subspace_indices:list[int] = field(default = [],init=False)  # Default to None, set in __post_init__
    pulse_duration:float  = field(default=.1,init=True)
    pulse_time_steps: int = field(default=50,init=True)
    subspace_norm_threshold: float = 1e-9

    #Worker processes used by simulate_data. 1 = serial (default), -1 = all CPU cores.
    #Windows are independent (each starts from initial_state), so results are identical to serial.
    #On Windows the calling script MUST put its top-level code under `if __name__ == "__main__":`,
    #otherwise every worker re-runs that script when it starts.
    n_jobs: int = 1
    #Inputs with fewer windows than this are always simulated serially (pool startup costs a few seconds)
    min_parallel_windows: int = 200



    # def __post_init__(self):

    
    #     if len(self.subspace_indices) == 0:
    #         self.subspace_indices = np.arange(0,self.N).tolist()

    #     self.subspace_dim = len(self.subspace_indices)

    #     # # CRITICAL: Pass the execution to the next class in the chain!
    #     # if hasattr(super(), '__post_init__'):
    #     #     super().__post_init__()
    
    
    @property
    def output_offset(self) -> int:
        #Column i of simulate_data comes from window u[i : i+window_size], so its last input is u[i+window_size-1]
        return self.window_size - 1

    def _simulate_window(self,window_data):
        state = self.initial_state
        dynamics = []
        for pulse_amp in window_data:

            tlist = np.linspace(0, self.pulse_duration, self.pulse_time_steps) 
            """
            This might need to be changed later to H_int + H_base when we 
            have more than 1 qubit because the rotating frame for multiple qubits
            will still have precession of other qubits
            
            """
            result = qt.mesolve(self.H_base +self.H_interaction*pulse_amp, state, tlist, self.collapse_ops)
            state = result.states[-1]
            dynamics.append(result)
        

        # Process state through the normalization function. Is valid will be False if the norm is smaller than the threshold
        #******CRITICAL****:  Currently this only works with reservoirs that are not tensor products of multiple qubits
        # if self.subspace_dim < self.N:
        #     state, is_valid = self._normalize_subspace(state)

        #     #Assuming norm is large enough calculate expectation values, otherwise just 
        #     if is_valid:
        #         features = np.array([qt.expect(op, state=state) for op in self.measurement_ops])
        #     else:
        #         features = np.zeros(len(self.measurement_ops))
        # else:

        #Calculate features (expected values of operators) and add an offset bias
        features= np.array([1]+ [qt.expect(op, state=state) for op in self.measurement_ops])
        
        return features

    def _simulate_windows(self, time_series) -> np.ndarray:
        """
        Features for every full window of time_series, shape (n_features, n_windows).
        Column i comes from window time_series[i : i + window_size]. Runs in parallel when n_jobs != 1.
        """
        time_series = np.asarray(time_series)
        n_windows = len(time_series) - self.window_size + 1
        if n_windows <= 0:
            return np.zeros((len(self.measurement_ops) + 1, 0))
        windows = [time_series[i:i + self.window_size] for i in range(n_windows)]

        n_jobs = _available_cpus() if self.n_jobs == -1 else self.n_jobs
        n_jobs = min(n_jobs, n_windows)
        if n_jobs <= 1 or n_windows < self.min_parallel_windows:
            return np.array([self._simulate_window(w) for w in windows]).T

        # Contiguous chunks, several per worker so they finish at about the same time.
        # Each worker gets a copy of this reservoir once (initializer), then only window data per chunk.
        n_chunks = min(n_windows, 4 * n_jobs)
        bounds = np.linspace(0, n_windows, n_chunks + 1).astype(int)
        chunks = [windows[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        # "spawn" (fresh interpreter per worker) on every OS, so Linux/macOS/Windows behave the same and Linux
        # avoids fork()ing a process whose BLAS/numpy threads are already running (can deadlock)
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_window_worker, initargs=(self,)) as pool:
            results = list(pool.map(_simulate_window_chunk, chunks))   # map keeps chunk order
        return np.concatenate(results, axis=0).T

    def simulate_window_dynamics(self, window_data):
        """Run one window and return the full time trace of each measurement operator.

        Returns:
            times: (n_pulses * pulse_time_steps,) times, continuous across pulses
            expect: (n_ops, n_times) expectation values
            pulse_edges: start time of each pulse (for plotting boundaries)
        """
        state = self.initial_state
        tlist = np.linspace(0, self.pulse_duration, self.pulse_time_steps)
        times, traces, pulse_edges = [], [], []

        for k, pulse_amp in enumerate(window_data):
            result = qt.mesolve(self.H_interaction * pulse_amp, state, tlist, self.collapse_ops,
                                e_ops=self.measurement_ops,
                                options={"store_final_state": True})
            state = result.final_state

            # drop the first point after pulse 0 so the boundary points aren't duplicated
            s = 0 if k == 0 else 1
            t0 = k * self.pulse_duration
            times.append(tlist[s:] + t0)
            traces.append(np.array(result.expect)[:, s:])
            pulse_edges.append(t0)

        return np.concatenate(times), np.concatenate(traces, axis=1), np.array(pulse_edges)

    def plot_window_dynamics(self, window, labels=None,file_name:str = "test_dynamics.png"):
        times, expect, edges = self.simulate_window_dynamics(window)
        fig, (ax_in, ax_ex) = plt.subplots(2, 1, sharex=True, figsize=(10, 5),
                                        gridspec_kw={"height_ratios": [1, 3]})

        ax_in.step(np.append(edges, edges[-1] + self.pulse_duration),
                np.append(window, window[-1]), where="post", color="black")
        ax_in.set_ylabel("pulse amp")

        for i, trace in enumerate(expect):
            ax_ex.plot(times, trace, label=labels[i] if labels else f"op {i}")
        for e in edges:
            ax_ex.axvline(e, color="gray", lw=0.5, alpha=0.4)

        ax_ex.set_xlabel("time")
        ax_ex.set_ylabel("⟨O⟩")
        ax_ex.legend()
        plt.tight_layout()
        folder = os.path.join(os.path.curdir,"test_dynamics")
        os.makedirs(folder,exist_ok = True)
        plt.savefig(os.path.join(folder,file_name))

    # def _normalize_subspace(self, state: qt.Qobj) -> tuple[qt.Qobj, bool]:
        
    #     """
    #     Extracts, checks, and renormalizes a state. Returns the new normalized state

    #     This method is only meant to be called internally
        
    #     """
    #     if self.subspace_dim == self.N:
    #         return state, True
            
    #     if state.type == 'ket':
    #         state = qt.ket2dm(state)
            
    #     state_matrix = np.array(state.full(), dtype=complex)
        
    #     # Slice & calculate trace
    #     start = self.subspace_start_index
    #     end = start + self.subspace_dim
    #     subspace_trace = np.trace(state_matrix[start:end, start:end])
        
    #     if np.abs(subspace_trace) <= self.subspace_norm_threshold:
    #         return state, False  # Mark as invalid to set features to zero
            
    #     return qt.Qobj(state_matrix / subspace_trace, dims=state.dims), True

        


@dataclass(kw_only=True)
class QRCTimeSeries(RCTimeSeries,QRC):

    def __post_init__(self):
  
        # CRITICAL: Pass the execution to the next class in the chain!
        if hasattr(super(), '__post_init__'):
            super().__post_init__()

    #train, test and _align are inherited from RC / RCTimeSeries

    #Returns results vector of dimension len(time_series) - window_size + 1 (one column per full window)
    def simulate_data(self,time_series,is_train:bool,plot_dynamics:bool = True) -> np.ndarray:
        #One column per full window, run in parallel across windows when n_jobs != 1
        return self._simulate_windows(time_series)


@dataclass(kw_only=True)
class QRCClassification(RCClassification,QRC):
    def __post_init__(self):
  
        # CRITICAL: Pass the execution to the next class in the chain!
        if hasattr(super(), '__post_init__'):
            super().__post_init__()

    
    def simulate_data(self,time_series,is_train:bool,save_dynamics:bool = False):
        #One column per full window, run in parallel across windows when n_jobs != 1
        return self._simulate_windows(time_series)


# @dataclass(kw_only=True)
# class QRCClassificationUpgraded(QRCClassification):

#     pulse_durations: np.ndarray

#     def __post_init__(self):
  
#         # CRITICAL: Pass the execution to the next class in the chain!
#         if hasattr(super(), '__post_init__'):
#             super().__post_init__()
        
#         # if self.pulse_durations.shape[1] != self.window_size or len(self.pulse_durations.shape) !=2:
#         #     raise ValueError(
#         #         f"pulse_durations must by a 2D numpy array with second index having dimension of window_size"
#         #         f"Window size is {self.window_size} and your dimension is {self.pulse_duration.shape[1]}"
#         #     )

#     def _simulate_window(self, window_data,save_dynamics:bool):
#         features = []
#         state = self.initial_state
#         for j,pulse_duration_list in enumerate(self.pulse_durations):
#             for i,pulse_amp in enumerate(window_data):

#                 tlist = np.linspace(0, pulse_duration_list[i], self.pulse_time_steps) 

#                 """
#                 This might need to be changed later to H_int + H_base when we 
#                 have more than 1 qubit because the rotating frame for multiple qubits
#                 will still have precession of other qubits
                
#                 """

#                 result = qt.mesolve(self.H_interaction*pulse_amp, state, tlist, self.collapse_ops)
#                 if save_dynamics:
#                     self.dynamics_data.append([[qt.expect(op, state=state) for op in self.measurement_ops] for state in result.states])
#                 state = result.states[-1]
        

#             # Process state through the normalization function. Is valid will be False if the norm is smaller than the threshold
#             #******CRITICAL****:  Currently this only works with reservoirs that are not tensor products of multiple qubits
#             # if self.subspace_dim < self.N:
#             #     state, is_valid = self._normalize_subspace(state)

#             #     #Assuming norm is large enough calculate expectation values, otherwise just 
#             #     if is_valid:
#             #         features.append(np.array([qt.expect(op, state=state) for op in self.measurement_ops]))
#             #     else:
#             #         features.append(np.zeros(len(self.measurement_ops)))
#             # else:
#             features.append(np.array([qt.expect(op, state=state) for op in self.measurement_ops]))
        
#         features = np.asarray(features).ravel()

#         return features
            
def normalize_subspace(state: qt.Qobj,subspace_dim:int,subspace_start_index:int,threshold = 1e-12) -> tuple[qt.Qobj, bool]:
        
        """
        Extracts, checks, and renormalizes a state. Returns the new normalized state

        This method is only meant to be called internally
        
        """
        # if subspace_dim == state.dims:
        #     return state, True
            
        if state.type == 'ket':
            state = qt.ket2dm(state)
            
        state_matrix = np.array(state.full(), dtype=complex)
        
        # Slice & calculate trace
        start = subspace_start_index
        end = start + subspace_dim
        subspace_trace = np.trace(state_matrix[start:end, start:end])
        
        if np.abs(subspace_trace) <= threshold:
            return state, False  # Mark as invalid to set features to zero
            
        return qt.Qobj(state_matrix / subspace_trace, dims=state.dims), True
