##################
#  MEGNO         #
##################
# Lucas Soares, Tiago Francisco, Giovana Ramon, Othon Winter
# Python3

import numpy as np
import matplotlib
import os
import time
from datetime import datetime
from pathlib import Path


matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp
from concurrent.futures import ProcessPoolExecutor, as_completed

# inicital conditions
theta0 = 0.0
omega = 0.80

# Initial-condition grid
theta_dot_values = np.linspace(-1.0, 4.0, 300)
ecc_values = np.linspace(0.0, 0.2, 300)

# Number of orbits
Norbits = 1000
Torb = 2.0 * np.pi

# Numerical tolerances
rtol = 1e-11
atol = 1e-13

# Number of parallel processes
# Adjust according to computer capabilities.
NWORKERS = min(28, os.cpu_count() or 1)

# Initial conditions per batch -> for create batches
BATCH_SIZE = 10

# Matrix update frequency
CHECKPOINT_INTERVAL = 1000

# Terminal message frequency
REPORT_INTERVAL = 100

# output files
FILE_PARTIAL = "MEGNO_partial_results.txt"

FILE_MEAN = "MEGNO_mean.txt"
FILE_INSTANT = "MEGNO_inst.txt"

FILE_ECC = "ecc_values.txt"
FILE_THETA = "theta_dot_values.txt"

FILE_MAP_MEAN = "mapa_MEGNO_mean.png"
FILE_MAP_INSTANT = "mapa_MEGNO_inst.png"


# eqs. of motion and variational eqs.
# V and W are variables to assist with numerical integration
def equations(t, X, ecc):

    theta, v, f, dtheta, dv, W, V = X

    r = (1.0 - ecc**2) / (1.0 + ecc * np.cos(f))

    fdot = (1.0 + ecc * np.cos(f))**2 / (
        1.0 - ecc**2
    )**1.5

    thetadot = v

    vdot = -(omega**2 / (2.0 * r**3)) * np.sin(
        2.0 * (theta - f)
    )

    dthetadot = dv

    dvdot = -(omega**2 / r**3) * np.cos(
        2.0 * (theta - f)
    ) * dtheta

    delta2 = dtheta**2 + dv**2

    q = (dtheta * dthetadot + dv * dvdot) / delta2

    dWdt = t * q

    if t > 1e-14:
        Y = 2.0 * W / t
    else:
        Y = 0.0

    dVdt = Y

    return [
        thetadot,
        vdot,
        fdot,
        dthetadot,
        dvdot,
        dWdt,
        dVdt
    ]

# given an initial condition, we integrate using this function
def integrate_case(ecc, v0):

    X = np.array([
        theta0,
        v0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0
    ], dtype=float)

    for orbit in range(1, Norbits + 1):

        t0 = (orbit - 1) * Torb
        tf = orbit * Torb

        sol = solve_ivp(
            equations,
            (t0, tf),
            X,
            args=(ecc,),
            method="DOP853",
            t_eval=[tf],
            rtol=rtol,
            atol=atol
        )

        if not sol.success:
            raise RuntimeError(sol.message)

        X = sol.y[:, -1]

        # Tangent-vector renormalization
        norm = np.sqrt(X[3]**2 + X[4]**2)

        if norm > 0.0:
            X[3] /= norm
            X[4] /= norm
        else:
            raise RuntimeError(
                "Norm of the tangent vector equal to zero"
            )

    Ttotal = Norbits * Torb

    Y_final = 2.0 * X[5] / Ttotal
    Ymean_final = X[6] / Ttotal

    return Y_final, Ymean_final


# receives the initial conditions and integrates
def process_batch(batch):
    results = []
    for i, j, ecc, v0 in batch:

        Y_final, Ymean_final = integrate_case(ecc, v0)

        results.append(
            (i, j, ecc, v0, Y_final, Ymean_final)
        )

    return results


# load previous results -> for github
# we have the final result and we can test the maps
def load_previous_results():
    shape = (len(ecc_values), len(theta_dot_values))
    MEGNO = np.full(shape, np.nan)
    MEGNO_mean = np.full(shape, np.nan)

    completed = set()

    if not os.path.exists(FILE_PARTIAL):
        return MEGNO, MEGNO_mean, completed

    if os.path.getsize(FILE_PARTIAL) == 0:
        return MEGNO, MEGNO_mean, completed

    print("\nVerificando resultados anteriores...")

    data = np.loadtxt(
        FILE_PARTIAL,
        comments="#",
        ndmin=2
    )

    for row in data:
        i = int(row[0])
        j = int(row[1])

        ecc = row[2]
        v0 = row[3]

        Y_final = row[4]
        Ymean_final = row[5]

        if not (0 <= i < shape[0] and 0 <= j < shape[1]):
            continue

        # Check whether the result matches the current grid
        if not np.isclose(ecc, ecc_values[i]):
            continue

        if not np.isclose(v0, theta_dot_values[j]):
            continue

        MEGNO[i, j] = Y_final
        MEGNO_mean[i, j] = Ymean_final

        completed.add((i, j))

    print(
        f"Resultados recuperados: {len(completed)}"
    )

    return MEGNO, MEGNO_mean, completed


def save_checkpoint(MEGNO, MEGNO_mean):
    np.savetxt(FILE_MEAN, MEGNO_mean, fmt="%.12e")
    np.savetxt(FILE_INSTANT, MEGNO, fmt="%.12e")

# save partial results
def append_partial_results(results, file_handle):
    for i, j, ecc, v0, Y_final, Ymean_final in results:
        file_handle.write(
            f"{i:d} {j:d} "
            f"{ecc:.12e} {v0:.12e} "
            f"{Y_final:.12e} {Ymean_final:.12e}\n"
        )

    # Flush the data to the file
    file_handle.flush()

    # Request the operating system to write the data to disk
    os.fsync(file_handle.fileno())


# organizes the initial conditions into batches
def create_batches(completed):
    cases = [
        (i, j, ecc, v0)
        for i, ecc in enumerate(ecc_values)
        for j, v0 in enumerate(theta_dot_values)
        if (i, j) not in completed
    ]

    batches = [
        cases[k:k + BATCH_SIZE]
        for k in range(0, len(cases), BATCH_SIZE)
    ]

    return batches



#time formatting -> used in linea's cluster
def format_time(seconds):
    seconds = int(max(0, seconds))
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60

    return f"{hours:02d}:{minutes:02d}:{secs:02d}"



# parallel comp. -> used in linea's cluster
def calculate_maps():
    MEGNO, MEGNO_mean, completed = load_previous_results()
    total_cases = len(ecc_values) * len(theta_dot_values)
    batches = create_batches(completed)
    initial_completed = len(completed)
    remaining_cases = total_cases - initial_completed

    # Save the axes so the matrices can be interpreted
    np.savetxt(FILE_ECC, ecc_values, fmt="%.12e")
    np.savetxt(FILE_THETA, theta_dot_values, fmt="%.12e")

    # Create the partial-results file if it does not already exist
    new_file = not os.path.exists(FILE_PARTIAL) or os.path.getsize(FILE_PARTIAL) == 0

    start_time = time.time()
    new_completed = 0

    print("\n" + "=" * 65)
    print("start megno")
    print("=" * 65)
    print(f"grid: {len(ecc_values)} x {len(theta_dot_values)}")
    print(f"Total IC: {total_cases}")
    print(f"orbits/condition: {Norbits}")
    print(f"remaining batches: {len(batches)}")
    print(f"finished ICs: {initial_completed}")
    print(f"remaining ICs: {remaining_cases}")
    print("=" * 65, flush=True)

    if remaining_cases == 0:
        print("all IC were computed.")
        return MEGNO, MEGNO_mean

    with open(FILE_PARTIAL, "a", buffering=1) as partial_file:

        if new_file:
            partial_file.write(
                "# i j ecc theta_dot Y_inst MEGNO_medio\n"
            )
            partial_file.flush()

        with ProcessPoolExecutor(
            max_workers=NWORKERS
        ) as executor:
            futures = [
                executor.submit(process_batch, batch)
                for batch in batches
            ]

            for future in as_completed(futures):
                results = future.result()
                # Update the matrices in memory
                for i, j, ecc, v0, Y_final, Ymean_final in results:
                    MEGNO[i, j] = Y_final
                    MEGNO_mean[i, j] = Ymean_final
                    completed.add((i, j))

                # Immediately write the batch to the partial-results TXT file
                append_partial_results(
                    results,
                    partial_file
                )

                new_completed += len(results)
                total_completed = len(completed)
                elapsed = time.time() - start_time

                # Processing speed
                if elapsed > 0:
                    speed = new_completed / elapsed
                else:
                    speed = 0.0
                pending = total_cases - total_completed
                if speed > 0:
                    eta = pending / speed
                else:
                    eta = 0.0
                progress = 100.0 * total_completed / total_cases

                # Update the matrices on disk
                if new_completed // CHECKPOINT_INTERVAL > (
                    new_completed - len(results)
                ) // CHECKPOINT_INTERVAL:
                    save_checkpoint(MEGNO, MEGNO_mean)
                # Terminal report
                if (
                    new_completed % REPORT_INTERVAL == 0
                    or new_completed == remaining_cases
                ):

                    now = datetime.now().strftime("%d/%m/%Y %H:%M:%S")

                    print(
                        f"[{now}] "
                        f"finished: {total_completed}/{total_cases} "
                        f"({progress:.2f}%) | "
                        f"speed: {speed:.2f} cases/s | "
                        f"time spent: {format_time(elapsed)} | "
                        f"remaining time: {format_time(eta)}",
                        flush=True
                    )
    # Save the complete matrices or the most recently computed state
    save_checkpoint(MEGNO, MEGNO_mean)
    elapsed = time.time() - start_time

    print("\nintegrations finished.")
    print(f"time of execution: {format_time(elapsed)}")

    return MEGNO, MEGNO_mean



#save final data
def save_data(MEGNO, MEGNO_mean):
    save_checkpoint(MEGNO, MEGNO_mean)
    np.savetxt(
        FILE_ECC,
        ecc_values,
        fmt="%.12e"
    )
    np.savetxt(
        FILE_THETA,
        theta_dot_values,
        fmt="%.12e"
    )




# mean megno map
def plot_mean(MEGNO_mean):
    plt.figure(figsize=(9, 7))
    plt.pcolormesh(
        theta_dot_values,
        ecc_values,
        MEGNO_mean,
        shading="auto",
        cmap="turbo",
        vmin=0,
        vmax=5
    )

    plt.colorbar(label=r"$\langle Y \rangle$")
    plt.xlabel(r"$\dot{\theta}$", fontsize=13)
    plt.ylabel(r"$e$", fontsize=13)
#    plt.title("mean megno")
    plt.tight_layout()
    plt.savefig(
        FILE_MAP_MEAN,
        dpi=300
    )
    plt.close()

# instantaneous megno map -> optional
def plot_instantaneous(MEGNO):
    plt.figure(figsize=(9, 7))
    plt.pcolormesh(
        theta_dot_values,
        ecc_values,
        MEGNO,
        shading="auto",
        cmap="turbo"
    )

    plt.colorbar(label=r"$Y$")
    plt.xlabel(r"$\dot{\theta}$", fontsize=13)
    plt.ylabel(r"$e$", fontsize=13)
 #   plt.title("instantaneous megno")
    plt.tight_layout()
    plt.savefig(
        FILE_MAP_INSTANT,
        dpi=300
    )
    plt.close()


# main
def main():
    start = time.time()
    MEGNO, MEGNO_mean = calculate_maps()
    print("\nsaving final data...", flush=True)
    save_data(MEGNO, MEGNO_mean)
    print("creating megno's map'...", flush=True)
    plot_mean(MEGNO_mean)
    print("creating instantaneous megno's maps'...", flush=True)
    plot_instantaneous(MEGNO)
    elapsed = time.time() - start


if __name__ == "__main__":
    main()
