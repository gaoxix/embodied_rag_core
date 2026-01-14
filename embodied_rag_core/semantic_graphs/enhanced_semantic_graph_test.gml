graph [
  node [
    id 0
    label "desk_1"
    type "object"
    position "[0,0,0]"
    summary "A wooden desk in the office area"
    embedding "[0.9,0.1,0.1]"
    level 0
  ]
  node [
    id 1
    label "chair_1"
    type "object"
    position "[1,0,0]"
    summary "An office chair near the desk"
    embedding "[0.85,0.15,0.1]"
    level 0
  ]
  node [
    id 2
    label "sofa_1"
    type "object"
    position "[0,3,0]"
    summary "A small sofa in the lounge"
    embedding "[0.1,0.9,0.1]"
    level 0
  ]
  node [
    id 3
    label "coffee_table_1"
    type "object"
    position "[0,4,0]"
    summary "Coffee table in front of the sofa"
    embedding "[0.1,0.85,0.15]"
    level 0
  ]
  node [
    id 4
    label "workspace_area"
    type "cluster"
    level 0
    position "[0.5,0,0]"
    summary "Workspace cluster"
    embedding "[0.8,0.2,0.1]"
  ]
  node [
    id 5
    label "lounge_area"
    type "cluster"
    level 0
    position "[0,3.5,0]"
    summary "Lounge cluster"
    embedding "[0.2,0.8,0.1]"
  ]
  node [
    id 6
    label "building"
    type "cluster"
    level 0
    position "[0.25,1.75,0]"
    summary "Test building"
    embedding "[0.5,0.5,0.1]"
  ]
  node [
    id 7
    label "area_1_cluster_0"
    type "cluster"
    level 1
    position [
      x 0.3333333333333333
      y 2.3333333333333335
      z 0.0
    ]
    name "cluster_area"
    summary "Offline summary placeholder"
    embedding 0.192
    embedding 0.509
    embedding 0.337
  ]
  edge [
    source 0
    target 4
    relationship "part_of"
  ]
  edge [
    source 0
    target 1
    relationship "east"
    distance 1.0
  ]
  edge [
    source 1
    target 4
    relationship "part_of"
  ]
  edge [
    source 1
    target 7
    relationship "part_of"
  ]
  edge [
    source 1
    target 6
    relationship "north"
    type "spatial"
    cardinal_direction "north"
    distance 1.9039432764659772
  ]
  edge [
    source 2
    target 5
    relationship "part_of"
  ]
  edge [
    source 2
    target 3
    relationship "north"
    distance 1.0
  ]
  edge [
    source 2
    target 7
    relationship "part_of"
  ]
  edge [
    source 2
    target 6
    relationship "south"
    type "spatial"
    cardinal_direction "south"
    distance 1.2747548783981961
  ]
  edge [
    source 3
    target 5
    relationship "part_of"
  ]
  edge [
    source 3
    target 7
    relationship "part_of"
  ]
  edge [
    source 3
    target 6
    relationship "south"
    type "spatial"
    cardinal_direction "south"
    distance 2.2638462845343543
  ]
  edge [
    source 4
    target 6
    relationship "part_of"
  ]
  edge [
    source 4
    target 7
    relationship "part_of"
  ]
  edge [
    source 5
    target 6
    relationship "part_of"
  ]
  edge [
    source 5
    target 7
    relationship "part_of"
  ]
  edge [
    source 6
    target 7
    relationship "part_of"
  ]
]
