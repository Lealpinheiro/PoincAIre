<h1 align="center">PoincAIré</h1>
<h3 align="center"> Classification Learning  of Spin–Orbit Dynamical Structures via Poincaré Surface of Section</h3>
    
<p>PoincAIré is an ensemble of open-source machine learning models designed to investigate the spin-orbit dynamics of an elongated satellite under the gravitational attraction of a central spherical body, where the shape of the satellite is characterized by the asymmetry parameter $\omega = \sqrt{3(B-A)/C}$ with $A < B < C$ representing the principal moments of inertia.</p>
                
<p>Through the Poincaré Surface of Section (PSS) technique, researchers can explore the spin-orbit phase space of the satellite across different initial orbital conditions and body shapes. However, manual visual classification of these sections across extensive parameter spaces is traditionally time-consuming and computationally expensive.</p>

<p>PoincAIré bridges this gap by employing machine learning to automatically classify PSS structures and predict dynamical states directly from initial conditions.</p>

## Repository Structure

The folders and files in this GitHub repository are organized as follows:

### `Dataset/`

This folder contains the datasets used to train and evaluate the machine learning models.

- **`Numerical_results.tar.xz`**: Contains the results of the numerical integrations used to generate the Poincaré Surface of Section (PSS) maps. These results were used to train and validate the image classification models.
- **`Image/`**: Contains the images generated from the PSS maps and used to train and evaluate the image classification models.
- **`dataset_XGBoost.csv`**: Contains the dataset used to train and evaluate the XGBoost model.

### `Examples/`

Contains example Python scripts demonstrating how to use the trained machine learning models to classify dynamical regimes and identify spin–orbit resonances.

### `Figures/`

Contains the figures used on the GitHub project website.

### `MEGNO/`

Contains the scripts used to calculate the Mean Exponential Growth factor of Nearby Orbits (MEGNO), along with the corresponding numerical results for the examples.

### `ML_model/`

Contains the trained Convolutional Neural Network (CNN) and XGBoost models.

- **CNN model:** Classifies the dynamical regime of a PSS trajectory based on its corresponding image.
- **XGBoost model:** Predicts the dynamical regime directly from the initial conditions of the system.

### `ML_train_scripts/`

Contains the Python scripts used to train the machine learning models.

### `rebound.tar.xz`

This compressed archive contains the REBOUND simulation package and the scripts required to generate PSS maps.

**Note:** The archive includes a specific version of the REBOUND package configured to run these scripts. If you use a different version of REBOUND, some modifications may be necessary to ensure compatibility.

The main simulation script is located at:

`rebound/run/PSS_map/problem.C`

To compile and run the simulation, open a terminal inside the `PSS_map` directory and execute the following commands:

```bash
make
./rebound
```

### `index.html`

Contains the HTML source code for the project's GitHub website.

```html
<p style="margin-top: 0;">
    We are part of the <strong>Grupo de Dinâmica Orbital e Planetologia (GDOP)</strong>
    at <strong>São Paulo State University (UNESP)</strong>.
</p>

<ul>
    <li>Othon C. Winter</li>
    <li>Tiago F. L. L. Pinheiro</li>
    <li>Giovana Ramon</li>
    <li>Lucas S. Pereira</li>
</ul>

<div class="section-block">
    <h2>Published Papers</h2>

    <p style="font-family: inherit;">
        Winter, O. C.; Pinheiro, T. F. L. L.; Ramon, G.; Pereira, L. S.; Callegari, N.<br>
        On the spin-orbit phase-space of an artificial satellite.<br>
        <em>European Physical Journal -- Special Topics</em>, 2025.<br>
        DOI: <a href="https://doi.org/10.1140/epjs/s11734-025-01868-6"
        style="color: var(--accent-soft);">
        10.1140/epjs/s11734-025-01868-6</a>
    </p>

    <p style="font-family: inherit; margin-top: 15px;">
        Ramon, G.; Pinheiro, T. F. L. L.; Pereira, L. S.; Winter, O. C.<br>
        PoincAIré: Classification Learning of Spin-Orbit Dynamical Structures via Poincaré Surface of Section.<br>
        <em>Nonlinear Dynamics</em> (Submitted).
    </p>
</div>
```
        </div>

