import json
import math
import itertools
import heapq

########################################################################

# Do not install any external packages. You can only use Python's default libraries such as:
# json, math, itertools, collections, functools, random, heapq, etc.

########################################################################


class Inference:
    def __init__(self, data):
        # parse inputs
        self.factors_count = data['Factors_Count']
        self.states_count = data['State_Count']
        self.num_observations = data['Number of Observations']
        self.observation_sequence = data['Observation Sequence']

        # read transitions
        tp = data['Transition Potentials']
        if isinstance(tp, dict):
            tp = list(tp.values())
        self.transition_potentials = tp

        # state-factor potentials flattened
        self.state_factor_potentials = list(data['State_Factor_Potentials'])

        # top-k param
        self.k = int(data.get('k', data.get('K', 2)))

        self.M = self.factors_count
        self.K = self.states_count
        self.T = self.num_observations
        self.S = self.K ** self.M

        # Normalize transition tables row-wise (prev -> next)
        norm_tp = []
        for f in range(self.M):
            flat = self.transition_potentials[f]
            norm_flat = []
            for prev in range(self.K):
                row = flat[prev*self.K:(prev+1)*self.K]
                s = sum(row)
                if s == 0.0:
                    norm_flat.extend([1.0/self.K]*self.K)
                else:
                    norm_flat.extend([float(x)/s for x in row])
            norm_tp.append(norm_flat)
        self.transition_potentials = norm_tp

        # Normalize state_factor_potentials blockwise: each block size K over obs
        norm_sf = []
        total_blocks = len(self.state_factor_potentials) // self.K
        for b in range(total_blocks):
            block = self.state_factor_potentials[b*self.K:(b+1)*self.K]
            s = sum(block)
            if s == 0.0:
                norm_sf.extend([1.0/self.K]*self.K)
            else:
                norm_sf.extend([float(x)/s for x in block])
        self.state_factor_potentials = norm_sf

        # precompute power multipliers for digit arithmetic
        self.powK = [ self.K ** (self.M - 1 - p) for p in range(self.M) ]

        # caches
        self._B = None
        self.scales = None

    # helpers
    def _index_to_digits(self, idx, length):
        digits = [0]*length
        for i in range(length-1, -1, -1):
            digits[i] = idx % self.K
            idx //= self.K
        return digits

    def _digits_to_index(self, digits):
        idx = 0
        for d in digits:
            idx = idx * self.K + d
        return idx

    # emission index: joint_digits followed by observation
    def _emission_index(self, joint_digits, obs):
        idx = 0
        for d in joint_digits:
            idx = idx * self.K + d
        idx = idx * self.K + obs
        return idx

    def _build_B(self):
        if self._B is not None:
            return self._B
        B = [ [0.0]*self.S for _ in range(self.T) ]
        for t in range(self.T):
            obs = self.observation_sequence[t]
            for j in range(self.S):
                digits = self._index_to_digits(j, self.M)
                idx = self._emission_index(digits, obs)
                B[t][j] = self.state_factor_potentials[idx]
        self._B = B
        return B

    # factorized contractions
    def _forward_contract(self, vec):
        """Vec length S -> produce X[j] = sum_i vec[i] * prod_f A_f(i_f->j_f).
           Implemented by sequential factor contractions; time O(M * S * K)."""
        M, K, S = self.M, self.K, self.S
        X = vec[:]  # start
        for f in range(M):
            row_f = self.transition_potentials[f]
            powf = self.powK[f]
            Y = [0.0] * S
            stride = powf * K
            for start in range(0, S, stride):
                for offset in range(powf):
                    base = start + offset
                    for jf in range(K):
                        s = 0.0
                        idx_j = base + jf*powf
                        for if_ in range(K):
                            idx_i = base + if_*powf
                            coeff = row_f[ if_*K + jf ]
                            if coeff != 0.0:
                                s += X[idx_i] * coeff
                        Y[idx_j] = s
            X = Y
        return X

    def _backward_contract(self, vec):
        """Given vec[j] (length S), compute W[i] = sum_j prod_f A_f(i_f->j_f) * vec[j].
           Implemented similarly to forward (but summing across target digits)."""
        M, K, S = self.M, self.K, self.S
        X = vec[:]
        for f in range(M):
            row_f = self.transition_potentials[f]
            powf = self.powK[f]
            Y = [0.0] * S
            stride = powf * K
            for start in range(0, S, stride):
                for offset in range(powf):
                    base = start + offset
                    for if_ in range(K):
                        s = 0.0
                        idx_i = base + if_*powf
                        for jf in range(K):
                            idx_j = base + jf*powf
                            coeff = row_f[ if_*K + jf ]
                            if coeff != 0.0:
                                s += coeff * X[idx_j]
                        Y[idx_i] = s
            X = Y
        return X

    # Core methods
    def get_z_value(self):
        """Forward pass factorized with scaling: returns partition function Z."""
        if self.T == 0:
            return 0.0
        B = self._build_B()
        S, T = self.S, self.T

        alpha = [B[0][j] for j in range(S)]
        c0 = sum(alpha)
        if c0 == 0.0:
            return 0.0
        alpha = [a / c0 for a in alpha]
        scales = [c0]

        for t in range(1, T):
            # contract alpha by transitions to get X
            X = self._forward_contract(alpha)
            # multiply by emission
            alpha_unnorm = [ X[j] * B[t][j] for j in range(S) ]
            ct = sum(alpha_unnorm)
            if ct == 0.0:
                return 0.0
            alpha = [v/ct for v in alpha_unnorm]
            scales.append(ct)

        # Z = product of scales
        Z = 1.0
        for s in scales:
            Z *= s
        return Z

    def compute_marginals(self):
        """Factorized forward-backward -> marginals over each S_f_t."""
        if self.T == 0:
            return []
        B = self._build_B()
        S, T, M, K = self.S, self.T, self.M, self.K

        # forward with scaling, store alphas
        alpha_list = [None]*T
        alpha = [B[0][j] for j in range(S)]
        c0 = sum(alpha)
        if c0 == 0.0:
            return [ [0.0]*K for _ in range(M*T) ]
        alpha = [a / c0 for a in alpha]
        alpha_list[0] = alpha[:]
        scales = [c0]

        for t in range(1, T):
            X = self._forward_contract(alpha)
            alpha_unnorm = [ X[j] * B[t][j] for j in range(S) ]
            ct = sum(alpha_unnorm)
            if ct == 0.0:
                return [ [0.0]*K for _ in range(M*T) ]
            alpha = [v/ct for v in alpha_unnorm]
            alpha_list[t] = alpha[:]
            scales.append(ct)

        # backward scaled
        beta_list = [None]*T
        beta = [1.0]*S
        beta_list[T-1] = beta[:]
        for t in range(T-2, -1, -1):
            V = [ B[t+1][j] * beta_list[t+1][j] for j in range(S) ]
            W = self._backward_contract(V)
            ct1 = scales[t+1]
            if ct1 == 0.0:
                return [ [0.0]*K for _ in range(M*T) ]
            beta = [ w/ct1 for w in W ]
            beta_list[t] = beta[:]

        # joint posteriors at each time and marginals
        marginals = [ [0.0]*K for _ in range(M*T) ]
        for t in range(T):
            joint = [ alpha_list[t][j] * beta_list[t][j] for j in range(S) ]
            ssum = sum(joint)
            if ssum == 0.0:
                continue
            joint = [ v/ssum for v in joint ]
            for j in range(S):
                p = joint[j]
                if p == 0.0:
                    continue
                rem = j
                for f in range(M-1, -1, -1):
                    digit = rem % K
                    rem //= K
                    marginals[t*M + f][digit] += p
        return marginals

    def compute_top_k(self):
        """Exact factorized k-best (dynamic programming across time, factorized merging per time-step).
           Complexity: O(k * T * M * K^{M+1} * logK) practical.
        """
        k = max(1, int(self.k))
        if self.T == 0:
            return []

        B = self._build_B()
        M, K, S, T = self.M, self.K, self.S, self.T

        prev_lists = [ [] for _ in range(S) ]
        for j in range(S):
            ls = math.log(B[0][j]) if B[0][j] > 0.0 else float('-inf')
            if ls != float('-inf'):
                prev_lists[j].append((ls, [j]))

        # iterate through times
        for t in range(1, T):
            cur_lists = [ [] for _ in range(S) ]
            for prev_idx in range(S):
                for (pscore, ppath) in prev_lists[prev_idx]:
                    cur_lists[prev_idx].append((pscore, prev_idx, ppath))

            # Now iterate factors
            for f in range(self.M):
                powf = self.powK[f]
                next_lists = [ [] for _ in range(S) ]
                stride = powf * K
                for start in range(0, S, stride):
                    for offset in range(powf):
                        base = start + offset
                        groups = [ cur_lists[ base + if_*powf ] for if_ in range(K) ]
                        for jf in range(K):
                            tgt_idx = base + jf * powf
                            heap = []
                            heappush = heapq.heappush
                            heappop = heapq.heappop
                            for prev_if in range(K):
                                group = groups[prev_if]
                                if not group:
                                    continue
                                trans_log = math.log(self.transition_potentials[f][ prev_if * K + jf ]) if self.transition_potentials[f][ prev_if * K + jf ]>0.0 else float('-inf')
                                if trans_log == float('-inf'):
                                    continue
                                for (pscore, pprev_idx, ppath) in group:
                                    if pscore == float('-inf'):
                                        continue
                                    newscore = pscore + trans_log
                                    if len(heap) < k:
                                        heappush(heap, (newscore, pprev_idx, ppath))
                                    else:
                                        if newscore > heap[0][0]:
                                            heappop(heap)
                                            heappush(heap, (newscore, pprev_idx, ppath))
                            if heap:
                                entries = [ (s, pi, pp) for (s, pi, pp) in heap ]
                                entries.sort(key=lambda x: x[0], reverse=True)
                                next_lists[tgt_idx].extend(entries)
                for idx in range(S):
                    if next_lists[idx]:
                        entries = next_lists[idx]
                        if len(entries) > k:
                            entries.sort(key=lambda x: x[0], reverse=True)
                            entries = entries[:k]
                        next_lists[idx] = entries
                cur_lists = next_lists

            new_prev_lists = [ [] for _ in range(S) ]
            for j in range(S):
                if not cur_lists[j]:
                    continue
                heap = []
                heappush = heapq.heappush
                heappop = heapq.heappop
                add_logB = math.log(B[t][j]) if B[t][j] > 0.0 else float('-inf')
                if add_logB == float('-inf'):
                    continue
                for (tscore, pprev_idx, ppath) in cur_lists[j]:
                    fullscore = tscore + add_logB
                    newpath = ppath + [j]
                    if len(heap) < k:
                        heappush(heap, (fullscore, newpath))
                    else:
                        if fullscore > heap[0][0]:
                            heappop(heap)
                            heappush(heap, (fullscore, newpath))
                if heap:
                    arr = [ (s, p) for (s,p) in heap ]
                    arr.sort(key=lambda x: x[0], reverse=True)
                    new_prev_lists[j] = [ (s, p) for (s,p) in arr ]
            prev_lists = new_prev_lists

        # After final time-step, collect all candidates from prev_lists and pick global top-k
        final_cands = []
        for j in range(S):
            for (s, path) in prev_lists[j]:
                final_cands.append((s, path))
        if not final_cands:
            return []
        final_cands.sort(key=lambda x: x[0], reverse=True)
        topk = final_cands[:self.k]

        logZ = None
        Z = self.get_z_value()
        if Z <= 0.0:
            logZ = float('-inf')
        else:
            logZ = math.log(Z)

        results = []
        for (logscore, path) in topk:
            if logscore == float('-inf') or logZ == float('-inf'):
                prob = 0.0
            else:
                val = logscore - logZ
                prob = 0.0 if val <= -745 else math.exp(val)
            assignment = []
            for joint_idx in path:
                digits = self._index_to_digits(joint_idx, self.M)
                assignment.extend(digits)
            results.append({"assignment": assignment, "probability": prob})
        return results



########################################################################

# Do not change anything below this line

########################################################################

class Get_Input_and_Check_Output:
    def __init__(self, file_name):
        with open(file_name, 'r') as file:
            self.data = json.load(file)
    
    def get_output(self):
        n = len(self.data)
        output = []
        for i in range(n):
            inference = Inference(self.data[i]['Input'])
            z_value = inference.get_z_value()
            marginals = inference.compute_marginals()
            top_k_assignments = inference.compute_top_k()
            output.append({
                'Marginals': marginals,
                'Top_k_assignments': top_k_assignments,
                'Z_value' : z_value
            })
        self.output = output

    def write_output(self, file_name):
        with open(file_name, 'w') as file:
            json.dump(self.output, file, indent=4)


if __name__ == '__main__':
    evaluator = Get_Input_and_Check_Output('TestCases.json')
    # evaluator = Get_Input_and_Check_Output('big_testcase.json')
    evaluator.get_output()
    evaluator.write_output('Sample_Testcase_Output.json')
    # evaluator.write_output('big_testcase_Output.json')