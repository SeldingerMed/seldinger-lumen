# Tools

The release checks run in CI and by hand: the open/closed firewall, the environment checker, the replay check and the helpers around them.

## entrances
- firewall: every committed file is read for banned code, private data and geometry outside the open cases
  handler: main in tools/check_firewall.py
  trust: contribution

## invariants
- private data refused inside a case: A file marked private patient data is refused even inside the folder of an open case.
  over: a case asset carrying the private marker, in a case whose card has an open licence
  via: test_private_data_is_refused_even_inside_an_open_case
  because: an open case's approval would otherwise cover whatever is dropped into its folder, and private patient geometry would ship under Apache-2.0
  crossing: contribution -> repository
  entrances: firewall
  refuted: dropped the check that a case file holds only its own kind of geometry -> test_private_data_is_refused_even_inside_an_open_case went red (2026-12-05)
  kinds: none
- open cases carry an open licence and credit: A case is allowed only when its card names an open licence, a citation and a source.
  over: a non-commercial licence, no licence, an empty citation and an empty source URL
  via: test_a_case_without_an_open_licence_or_credit_is_refused
  because: scan geometry under a non-commercial or unknown licence contaminates the Apache-2.0 release, and geometry with no credit breaks the terms it was shared under
  refuted: dropped the licence, citation and source checks one at a time -> test_a_case_without_an_open_licence_or_credit_is_refused went red each time (2026-12-05)
  kinds: none
- scan geometry stays in the cases: Geometry that came from a scan is refused anywhere outside the open cases, compressed or not.
  over: a copy of a case asset and a plain scan-marked file, both placed under data/
  via: test_patient_geometry_outside_the_cases_is_refused_even_gzipped
  because: only a case folder has a card that says where the geometry came from and under what licence
  refuted: approved scan geometry outside lumen/cases/ -> test_patient_geometry_outside_the_cases_is_refused_even_gzipped went red (2026-12-05)
  kinds: none
- surface files stay in the cases: A surface or image file, which carries no word of where it came from, is refused anywhere outside the open cases.
  over: an npz, an STL, a gzipped NIfTI and an NRRD file placed under data/, beside a case's own surface
  via: test_surface_files_outside_the_cases_are_refused
  because: such a file could be patient-derived and nothing in it would say so
  refuted: stopped refusing a surface or image file outside the open cases -> test_surface_files_outside_the_cases_are_refused went red (2026-12-05)
  kinds: none
