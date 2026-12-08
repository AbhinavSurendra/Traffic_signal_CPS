; benchmark generated from python API
(set-info :status unknown)
(declare-fun lo_q () Real)
(declare-fun lo_arr () Real)
(declare-fun lo_sat () Real)
(declare-fun lo_rho_0 () Real)
(declare-fun lo_rho_1 () Real)
(declare-fun lo_rho_2 () Real)
(declare-fun lo_rho_3 () Real)
(declare-fun lo_rho_4 () Real)
(declare-fun lo_rho_5 () Real)
(declare-fun lo_rho_6 () Real)
(declare-fun lo_rho_7 () Real)
(declare-fun lo_rho_8 () Real)
(declare-fun lo_rho_9 () Real)
(assert
 (>= lo_q 0.0))
(assert
 (>= lo_arr 0.0))
(assert
 (>= lo_sat 0.0))
(assert
 (>= (/ 9.0 16.0) lo_sat))
(assert
 (>= lo_rho_0 0.0))
(assert
 (>= (/ 3.0 20.0) lo_rho_0))
(assert
 (>= lo_rho_1 0.0))
(assert
 (>= (/ 3.0 20.0) lo_rho_1))
(assert
 (>= lo_rho_2 0.0))
(assert
 (>= (/ 3.0 20.0) lo_rho_2))
(assert
 (>= lo_rho_3 0.0))
(assert
 (>= (/ 3.0 20.0) lo_rho_3))
(assert
 (>= lo_rho_4 0.0))
(assert
 (>= (/ 3.0 20.0) lo_rho_4))
(assert
 (>= lo_rho_5 0.0))
(assert
 (>= (/ 3.0 20.0) lo_rho_5))
(assert
 (>= lo_rho_6 0.0))
(assert
 (>= (/ 3.0 20.0) lo_rho_6))
(assert
 (>= lo_rho_7 0.0))
(assert
 (>= (/ 3.0 20.0) lo_rho_7))
(assert
 (>= lo_rho_8 0.0))
(assert
 (>= (/ 3.0 20.0) lo_rho_8))
(assert
 (>= lo_rho_9 0.0))
(assert
 (>= (/ 3.0 20.0) lo_rho_9))
(assert
 (let ((?x121 (ite (<= (/ 9.0 16.0) lo_sat) (/ 9.0 16.0) lo_sat)))
(let ((?x119 (* 15.0 lo_rho_9)))
(let ((?x123 (ite (<= ?x119 ?x121) ?x119 ?x121)))
(let ((?x114 (* 5.0 (- (/ 3.0 20.0) lo_rho_9))))
(let ((?x112 (* 15.0 lo_rho_8)))
(let ((?x116 (ite (<= ?x112 ?x114) ?x112 ?x114)))
(let ((?x118 (ite (<= (/ 9.0 16.0) ?x116) (/ 9.0 16.0) ?x116)))
(let ((?x124 (/ 1.0 15.0)))
(let ((?x154 (+ lo_rho_9 (* ?x124 (- ?x118 ?x123)))))
(let ((?x107 (* 5.0 (- (/ 3.0 20.0) lo_rho_8))))
(let ((?x105 (* 15.0 lo_rho_7)))
(let ((?x109 (ite (<= ?x105 ?x107) ?x105 ?x107)))
(let ((?x111 (ite (<= (/ 9.0 16.0) ?x109) (/ 9.0 16.0) ?x109)))
(let ((?x151 (+ lo_rho_8 (* ?x124 (- ?x111 ?x118)))))
(let ((?x100 (* 5.0 (- (/ 3.0 20.0) lo_rho_7))))
(let ((?x98 (* 15.0 lo_rho_6)))
(let ((?x102 (ite (<= ?x98 ?x100) ?x98 ?x100)))
(let ((?x104 (ite (<= (/ 9.0 16.0) ?x102) (/ 9.0 16.0) ?x102)))
(let ((?x148 (+ lo_rho_7 (* ?x124 (- ?x104 ?x111)))))
(let ((?x93 (* 5.0 (- (/ 3.0 20.0) lo_rho_6))))
(let ((?x91 (* 15.0 lo_rho_5)))
(let ((?x95 (ite (<= ?x91 ?x93) ?x91 ?x93)))
(let ((?x97 (ite (<= (/ 9.0 16.0) ?x95) (/ 9.0 16.0) ?x95)))
(let ((?x145 (+ lo_rho_6 (* ?x124 (- ?x97 ?x104)))))
(let ((?x86 (* 5.0 (- (/ 3.0 20.0) lo_rho_5))))
(let ((?x84 (* 15.0 lo_rho_4)))
(let ((?x88 (ite (<= ?x84 ?x86) ?x84 ?x86)))
(let ((?x90 (ite (<= (/ 9.0 16.0) ?x88) (/ 9.0 16.0) ?x88)))
(let ((?x142 (+ lo_rho_5 (* ?x124 (- ?x90 ?x97)))))
(let ((?x79 (* 5.0 (- (/ 3.0 20.0) lo_rho_4))))
(let ((?x77 (* 15.0 lo_rho_3)))
(let ((?x81 (ite (<= ?x77 ?x79) ?x77 ?x79)))
(let ((?x83 (ite (<= (/ 9.0 16.0) ?x81) (/ 9.0 16.0) ?x81)))
(let ((?x139 (+ lo_rho_4 (* ?x124 (- ?x83 ?x90)))))
(let ((?x72 (* 5.0 (- (/ 3.0 20.0) lo_rho_3))))
(let ((?x70 (* 15.0 lo_rho_2)))
(let ((?x74 (ite (<= ?x70 ?x72) ?x70 ?x72)))
(let ((?x76 (ite (<= (/ 9.0 16.0) ?x74) (/ 9.0 16.0) ?x74)))
(let ((?x136 (+ lo_rho_3 (* ?x124 (- ?x76 ?x83)))))
(let ((?x65 (* 5.0 (- (/ 3.0 20.0) lo_rho_2))))
(let ((?x63 (* 15.0 lo_rho_1)))
(let ((?x67 (ite (<= ?x63 ?x65) ?x63 ?x65)))
(let ((?x69 (ite (<= (/ 9.0 16.0) ?x67) (/ 9.0 16.0) ?x67)))
(let ((?x133 (+ lo_rho_2 (* ?x124 (- ?x69 ?x76)))))
(let ((?x58 (* 5.0 (- (/ 3.0 20.0) lo_rho_1))))
(let ((?x56 (* 15.0 lo_rho_0)))
(let ((?x60 (ite (<= ?x56 ?x58) ?x56 ?x58)))
(let ((?x62 (ite (<= (/ 9.0 16.0) ?x60) (/ 9.0 16.0) ?x60)))
(let ((?x130 (+ lo_rho_1 (* ?x124 (- ?x62 ?x69)))))
(let ((?x51 (* 5.0 (- (/ 3.0 20.0) lo_rho_0))))
(let ((?x53 (ite (<= (/ 9.0 16.0) ?x51) (/ 9.0 16.0) ?x51)))
(let ((?x48 (+ lo_q lo_arr)))
(let ((?x49 (/ ?x48 1.0)))
(let ((?x55 (ite (<= ?x49 ?x53) ?x49 ?x53)))
(let ((?x127 (+ lo_rho_0 (* ?x124 (- ?x55 ?x62)))))
(or (< (- ?x48 (* 1.0 ?x55)) 0.0) (or (< ?x127 0.0) (< (/ 3.0 20.0) ?x127)) (or (< ?x130 0.0) (< (/ 3.0 20.0) ?x130)) (or (< ?x133 0.0) (< (/ 3.0 20.0) ?x133)) (or (< ?x136 0.0) (< (/ 3.0 20.0) ?x136)) (or (< ?x139 0.0) (< (/ 3.0 20.0) ?x139)) (or (< ?x142 0.0) (< (/ 3.0 20.0) ?x142)) (or (< ?x145 0.0) (< (/ 3.0 20.0) ?x145)) (or (< ?x148 0.0) (< (/ 3.0 20.0) ?x148)) (or (< ?x151 0.0) (< (/ 3.0 20.0) ?x151)) (or (< ?x154 0.0) (< (/ 3.0 20.0) ?x154)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
(check-sat)
