---
title: Gaussian Approximation of Dynamic Cavity Equations for Linearly-Coupled Stochastic
  Dynamics

# Authors
# A YAML list of author names
# If you created a profile for a user (e.g. the default `admin` user at `content/authors/admin/`), 
# write the username (folder name) here, and it will be replaced with their full name and linked to their profile.
authors:
- Mattia Tarabolo
- Luca Dall'Asta

# Author notes (such as 'Equal Contribution')
# A YAML list of notes for each author in the above `authors` list
author_notes: []

date: '2025-02-01'

# Date to publish webpage (NOT necessarily Bibtex publication's date).
publishDate: '2025-06-08T13:22:23.141851Z'

# Publication type.
# A single CSL publication type but formatted as a YAML list (for Hugo requirements).


# Publication name and optional abbreviated publication name.
publication: '*arXiv*'
publication_short: ''

doi: 10.48550/arXiv.2406.14200

abstract: Stochastic dynamics on sparse graphs and disordered systems often lead to
  complex behaviors characterized by heterogeneity in time and spatial scales, slow
  relaxation, localization, and aging phenomena. The mathematical tools and approximation
  techniques required to analyze these complex systems are still under development,
  posing significant technical challenges and resulting in a reliance on numerical
  simulations. We introduce a novel computational framework for investigating the
  dynamics of sparse disordered systems with continuous degrees of freedom. Starting
  with a graphical model representation of the dynamic partition function for a system
  of linearly-coupled stochastic differential equations, we use dynamic cavity equations
  on locally tree-like factor graphs to approximate the stochastic measure. Here,
  cavity marginals are identified with local functionals of single-site trajectories.
  Our primary approximation involves a second-order truncation of a small-coupling
  expansion, leading to a Gaussian form for the cavity marginals. For linear dynamics
  with additive noise, this method yields a closed set of causal integro-differential
  equations for cavity versions of one-time and two-time averages. These equations
  provide an exact dynamical description within the local tree-like approximation,
  retrieving classical results for the spectral density of sparse random matrices.
  Global constraints, non-linear forces, and state-dependent noise terms can be addressed
  using a self-consistent perturbative closure technique. The resulting equations
  resemble those of dynamical mean-field theory in the mode-coupling approximation
  used for fully-connected models. However, due to their cavity formulation, the present
  method can also be applied to ensembles of sparse random graphs and employed as
  a message-passing algorithm on specific graph instances.

# Summary. An optional shortened abstract.
summary: ''

tags:
- Condensed Matter - Disordered Systems and Neural Networks
- Condensed Matter - Statistical Mechanics
- Physics - Data Analysis Statistics and Probability

# Display this page in a list of Featured pages?
featured: false

# Links
url_pdf: ''
url_code: ''
url_dataset: ''
url_poster: ''
url_project: ''
url_slides: ''
url_source: ''
url_video: ''

# Custom links (uncomment lines below)
# links:
# - name: Custom Link
#   url: http://example.org

# Publication image
# Add an image named `featured.jpg/png` to your page's folder then add a caption below.
image:
  caption: ''
  focal_point: ''
  preview_only: false

# Associated Projects (optional).
#   Associate this publication with one or more of your projects.
#   Simply enter your project's folder or file name without extension.
#   E.g. `projects: ['internal-project']` links to `content/project/internal-project/index.md`.
#   Otherwise, set `projects: []`.
projects: []
links:
- name: arXiv
  url: https://arxiv.org/abs/2406.14200
---

Add the **full text** or **supplementary notes** for the publication here using Markdown formatting.
