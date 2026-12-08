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
(declare-fun hi_q () Real)
(declare-fun hi_arr () Real)
(declare-fun hi_sat () Real)
(declare-fun hi_rho_0 () Real)
(declare-fun hi_rho_1 () Real)
(declare-fun hi_rho_2 () Real)
(declare-fun hi_rho_3 () Real)
(declare-fun hi_rho_4 () Real)
(declare-fun hi_rho_5 () Real)
(declare-fun hi_rho_6 () Real)
(declare-fun hi_rho_7 () Real)
(declare-fun hi_rho_8 () Real)
(declare-fun hi_rho_9 () Real)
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
 (>= hi_q 0.0))
(assert
 (>= hi_arr 0.0))
(assert
 (>= hi_sat 0.0))
(assert
 (>= (/ 9.0 16.0) hi_sat))
(assert
 (>= hi_rho_0 0.0))
(assert
 (>= (/ 3.0 20.0) hi_rho_0))
(assert
 (>= hi_rho_1 0.0))
(assert
 (>= (/ 3.0 20.0) hi_rho_1))
(assert
 (>= hi_rho_2 0.0))
(assert
 (>= (/ 3.0 20.0) hi_rho_2))
(assert
 (>= hi_rho_3 0.0))
(assert
 (>= (/ 3.0 20.0) hi_rho_3))
(assert
 (>= hi_rho_4 0.0))
(assert
 (>= (/ 3.0 20.0) hi_rho_4))
(assert
 (>= hi_rho_5 0.0))
(assert
 (>= (/ 3.0 20.0) hi_rho_5))
(assert
 (>= hi_rho_6 0.0))
(assert
 (>= (/ 3.0 20.0) hi_rho_6))
(assert
 (>= hi_rho_7 0.0))
(assert
 (>= (/ 3.0 20.0) hi_rho_7))
(assert
 (>= hi_rho_8 0.0))
(assert
 (>= (/ 3.0 20.0) hi_rho_8))
(assert
 (>= hi_rho_9 0.0))
(assert
 (>= (/ 3.0 20.0) hi_rho_9))
(assert
 (<= lo_rho_0 hi_rho_0))
(assert
 (<= lo_rho_1 hi_rho_1))
(assert
 (<= lo_rho_2 hi_rho_2))
(assert
 (<= lo_rho_3 hi_rho_3))
(assert
 (<= lo_rho_4 hi_rho_4))
(assert
 (<= lo_rho_5 hi_rho_5))
(assert
 (<= lo_rho_6 hi_rho_6))
(assert
 (<= lo_rho_7 hi_rho_7))
(assert
 (<= lo_rho_8 hi_rho_8))
(assert
 (<= lo_rho_9 hi_rho_9))
(assert
 (<= lo_q hi_q))
(assert
 (<= lo_arr hi_arr))
(assert
 (>= lo_sat hi_sat))
(assert
 (let ((?x406 (ite (<= (/ 9.0 16.0) hi_sat) (/ 9.0 16.0) hi_sat)))
(let ((?x249 (* 15.0 hi_rho_9)))
(let ((?x397 (ite (<= ?x249 ?x406) ?x249 ?x406)))
(let ((?x472 (* 5.0 (- (/ 3.0 20.0) hi_rho_9))))
(let ((?x470 (* 15.0 hi_rho_8)))
(let ((?x250 (ite (<= ?x470 ?x472) ?x470 ?x472)))
(let ((?x248 (ite (<= (/ 9.0 16.0) ?x250) (/ 9.0 16.0) ?x250)))
(let ((?x124 (/ 1.0 15.0)))
(let ((?x424 (+ hi_rho_9 (* ?x124 (- ?x248 ?x397)))))
(let ((?x121 (ite (<= (/ 9.0 16.0) lo_sat) (/ 9.0 16.0) lo_sat)))
(let ((?x119 (* 15.0 lo_rho_9)))
(let ((?x123 (ite (<= ?x119 ?x121) ?x119 ?x121)))
(let ((?x114 (* 5.0 (- (/ 3.0 20.0) lo_rho_9))))
(let ((?x112 (* 15.0 lo_rho_8)))
(let ((?x116 (ite (<= ?x112 ?x114) ?x112 ?x114)))
(let ((?x118 (ite (<= (/ 9.0 16.0) ?x116) (/ 9.0 16.0) ?x116)))
(let ((?x154 (+ lo_rho_9 (* ?x124 (- ?x118 ?x123)))))
(let ((?x341 (* 5.0 (- (/ 3.0 20.0) hi_rho_8))))
(let ((?x243 (* 15.0 hi_rho_7)))
(let ((?x242 (ite (<= ?x243 ?x341) ?x243 ?x341)))
(let ((?x356 (ite (<= (/ 9.0 16.0) ?x242) (/ 9.0 16.0) ?x242)))
(let ((?x441 (+ hi_rho_8 (* ?x124 (- ?x356 ?x248)))))
(let ((?x107 (* 5.0 (- (/ 3.0 20.0) lo_rho_8))))
(let ((?x105 (* 15.0 lo_rho_7)))
(let ((?x109 (ite (<= ?x105 ?x107) ?x105 ?x107)))
(let ((?x111 (ite (<= (/ 9.0 16.0) ?x109) (/ 9.0 16.0) ?x109)))
(let ((?x151 (+ lo_rho_8 (* ?x124 (- ?x111 ?x118)))))
(let ((?x420 (* 5.0 (- (/ 3.0 20.0) hi_rho_7))))
(let ((?x297 (* 15.0 hi_rho_6)))
(let ((?x238 (ite (<= ?x297 ?x420) ?x297 ?x420)))
(let ((?x340 (ite (<= (/ 9.0 16.0) ?x238) (/ 9.0 16.0) ?x238)))
(let ((?x282 (+ hi_rho_7 (* ?x124 (- ?x340 ?x356)))))
(let ((?x100 (* 5.0 (- (/ 3.0 20.0) lo_rho_7))))
(let ((?x98 (* 15.0 lo_rho_6)))
(let ((?x102 (ite (<= ?x98 ?x100) ?x98 ?x100)))
(let ((?x104 (ite (<= (/ 9.0 16.0) ?x102) (/ 9.0 16.0) ?x102)))
(let ((?x148 (+ lo_rho_7 (* ?x124 (- ?x104 ?x111)))))
(let ((?x377 (* 5.0 (- (/ 3.0 20.0) hi_rho_6))))
(let ((?x269 (* 15.0 hi_rho_5)))
(let ((?x382 (ite (<= ?x269 ?x377) ?x269 ?x377)))
(let ((?x423 (ite (<= (/ 9.0 16.0) ?x382) (/ 9.0 16.0) ?x382)))
(let ((?x431 (+ hi_rho_6 (* ?x124 (- ?x423 ?x340)))))
(let ((?x93 (* 5.0 (- (/ 3.0 20.0) lo_rho_6))))
(let ((?x91 (* 15.0 lo_rho_5)))
(let ((?x95 (ite (<= ?x91 ?x93) ?x91 ?x93)))
(let ((?x97 (ite (<= (/ 9.0 16.0) ?x95) (/ 9.0 16.0) ?x95)))
(let ((?x145 (+ lo_rho_6 (* ?x124 (- ?x97 ?x104)))))
(let ((?x294 (* 5.0 (- (/ 3.0 20.0) hi_rho_5))))
(let ((?x301 (* 15.0 hi_rho_4)))
(let ((?x342 (ite (<= ?x301 ?x294) ?x301 ?x294)))
(let ((?x375 (ite (<= (/ 9.0 16.0) ?x342) (/ 9.0 16.0) ?x342)))
(let ((?x430 (+ hi_rho_5 (* ?x124 (- ?x375 ?x423)))))
(let ((?x86 (* 5.0 (- (/ 3.0 20.0) lo_rho_5))))
(let ((?x84 (* 15.0 lo_rho_4)))
(let ((?x88 (ite (<= ?x84 ?x86) ?x84 ?x86)))
(let ((?x90 (ite (<= (/ 9.0 16.0) ?x88) (/ 9.0 16.0) ?x88)))
(let ((?x142 (+ lo_rho_5 (* ?x124 (- ?x90 ?x97)))))
(let ((?x504 (* 5.0 (- (/ 3.0 20.0) hi_rho_4))))
(let ((?x461 (* 15.0 hi_rho_3)))
(let ((?x413 (ite (<= ?x461 ?x504) ?x461 ?x504)))
(let ((?x300 (ite (<= (/ 9.0 16.0) ?x413) (/ 9.0 16.0) ?x413)))
(let ((?x230 (+ hi_rho_4 (* ?x124 (- ?x300 ?x375)))))
(let ((?x79 (* 5.0 (- (/ 3.0 20.0) lo_rho_4))))
(let ((?x77 (* 15.0 lo_rho_3)))
(let ((?x81 (ite (<= ?x77 ?x79) ?x77 ?x79)))
(let ((?x83 (ite (<= (/ 9.0 16.0) ?x81) (/ 9.0 16.0) ?x81)))
(let ((?x139 (+ lo_rho_4 (* ?x124 (- ?x83 ?x90)))))
(let ((?x259 (* 5.0 (- (/ 3.0 20.0) hi_rho_3))))
(let ((?x308 (* 15.0 hi_rho_2)))
(let ((?x459 (ite (<= ?x308 ?x259) ?x308 ?x259)))
(let ((?x460 (ite (<= (/ 9.0 16.0) ?x459) (/ 9.0 16.0) ?x459)))
(let ((?x332 (+ hi_rho_3 (* ?x124 (- ?x460 ?x300)))))
(let ((?x72 (* 5.0 (- (/ 3.0 20.0) lo_rho_3))))
(let ((?x70 (* 15.0 lo_rho_2)))
(let ((?x74 (ite (<= ?x70 ?x72) ?x70 ?x72)))
(let ((?x76 (ite (<= (/ 9.0 16.0) ?x74) (/ 9.0 16.0) ?x74)))
(let ((?x136 (+ lo_rho_3 (* ?x124 (- ?x76 ?x83)))))
(let ((?x359 (* 5.0 (- (/ 3.0 20.0) hi_rho_2))))
(let ((?x385 (* 15.0 hi_rho_1)))
(let ((?x384 (ite (<= ?x385 ?x359) ?x385 ?x359)))
(let ((?x246 (ite (<= (/ 9.0 16.0) ?x384) (/ 9.0 16.0) ?x384)))
(let ((?x284 (+ hi_rho_2 (* ?x124 (- ?x246 ?x460)))))
(let ((?x65 (* 5.0 (- (/ 3.0 20.0) lo_rho_2))))
(let ((?x63 (* 15.0 lo_rho_1)))
(let ((?x67 (ite (<= ?x63 ?x65) ?x63 ?x65)))
(let ((?x69 (ite (<= (/ 9.0 16.0) ?x67) (/ 9.0 16.0) ?x67)))
(let ((?x133 (+ lo_rho_2 (* ?x124 (- ?x69 ?x76)))))
(let ((?x493 (* 5.0 (- (/ 3.0 20.0) hi_rho_1))))
(let ((?x245 (* 15.0 hi_rho_0)))
(let ((?x501 (ite (<= ?x245 ?x493) ?x245 ?x493)))
(let ((?x365 (ite (<= (/ 9.0 16.0) ?x501) (/ 9.0 16.0) ?x501)))
(let ((?x285 (+ hi_rho_1 (* ?x124 (- ?x365 ?x246)))))
(let ((?x58 (* 5.0 (- (/ 3.0 20.0) lo_rho_1))))
(let ((?x56 (* 15.0 lo_rho_0)))
(let ((?x60 (ite (<= ?x56 ?x58) ?x56 ?x58)))
(let ((?x62 (ite (<= (/ 9.0 16.0) ?x60) (/ 9.0 16.0) ?x60)))
(let ((?x130 (+ lo_rho_1 (* ?x124 (- ?x62 ?x69)))))
(let ((?x273 (* 5.0 (- (/ 3.0 20.0) hi_rho_0))))
(let ((?x381 (ite (<= (/ 9.0 16.0) ?x273) (/ 9.0 16.0) ?x273)))
(let ((?x306 (+ hi_q hi_arr)))
(let ((?x351 (/ ?x306 1.0)))
(let ((?x443 (ite (<= ?x351 ?x381) ?x351 ?x381)))
(let ((?x466 (+ hi_rho_0 (* ?x124 (- ?x443 ?x365)))))
(let ((?x51 (* 5.0 (- (/ 3.0 20.0) lo_rho_0))))
(let ((?x53 (ite (<= (/ 9.0 16.0) ?x51) (/ 9.0 16.0) ?x51)))
(let ((?x48 (+ lo_q lo_arr)))
(let ((?x49 (/ ?x48 1.0)))
(let ((?x55 (ite (<= ?x49 ?x53) ?x49 ?x53)))
(let ((?x127 (+ lo_rho_0 (* ?x124 (- ?x55 ?x62)))))
(or (> (- ?x48 (* 1.0 ?x55)) (- ?x306 (* 1.0 ?x443))) (> ?x127 ?x466) (> ?x130 ?x285) (> ?x133 ?x284) (> ?x136 ?x332) (> ?x139 ?x230) (> ?x142 ?x430) (> ?x145 ?x431) (> ?x148 ?x282) (> ?x151 ?x441) (> ?x154 ?x424))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
(check-sat)
