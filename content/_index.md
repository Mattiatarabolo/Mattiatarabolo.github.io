---
title: ''
date: 2025-06-08
type: landing

sections:
  - block: resume-biography-3
    id: about
    content:
      # Profile to show: data/authors/me.yaml
      username: me
      text: |-
        I am a researcher in statistical physics specializing in non-equilibrium dynamics on sparse graphs. I developed a framework to study high-dimensional stochastic systems using systematic weak-coupling expansions of dynamic cavity equations. I characterized stability in complex ecosystems, revealing how sparseness impacts Lotka-Volterra models. My work extends to neural networks and epidemiological inference, providing efficient algorithms for state reconstruction from sparse observations.
      button:
        text: Download CV
        url: /media/resume.pdf
      headings:
        about: 'About me'
        education: ''
        interests: ''
    design:
      background:
        gradient_mesh:
          enable: true
      name:
        size: md
      avatar:
        size: medium
        shape: circle

  - block: collection
    id: papers
    content:
      title: Recent Publications
      filters:
        folders:
          - publications
    design:
      view: citation

  - block: markdown
    id: contact
    content:
      title: Contact
      text: |-
        **Email:** m a t t i a [dot] t a r a b o l o [at] g m a i l [dot] c o m

        **Address:** Politecnico di Torino, DISAT, Corso Duca degli Abruzzi 24, 10129 Turin (TO), Italy ([map](https://maps.google.com/?q=Corso+Duca+degli+Abruzzi+24,+10129+Torino))

        **Directions:** Enter DISAT from entrance 1 and take the stairs to office "Sala Dottorandi" on floor 2.
    design:
      columns: '1'
---
