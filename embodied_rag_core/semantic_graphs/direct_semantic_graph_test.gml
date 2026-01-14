graph [
  directed 0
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
    level 1
    position "[0.5,0,0]"
    summary "Workspace cluster"
    embedding "[0.8,0.2,0.1]"
  ]
  node [
    id 5
    label "lounge_area"
    type "cluster"
    level 1
    position "[0,3.5,0]"
    summary "Lounge cluster"
    embedding "[0.2,0.8,0.1]"
  ]
  node [
    id 6
    label "building"
    type "cluster"
    level 2
    position "[0.25,1.75,0]"
    summary "Test building"
    embedding "[0.5,0.5,0.1]"
  ]
  edge [
    source 0
    target 4
    relationship "part_of"
  ]
  edge [
    source 1
    target 4
    relationship "part_of"
  ]
  edge [
    source 2
    target 5
    relationship "part_of"
  ]
  edge [
    source 3
    target 5
    relationship "part_of"
  ]
  edge [
    source 4
    target 6
    relationship "part_of"
  ]
  edge [
    source 5
    target 6
    relationship "part_of"
  ]
  edge [
    source 0
    target 1
    relationship "east"
    distance 1.0
  ]
  edge [
    source 2
    target 3
    relationship "north"
    distance 1.0
  ]
]
