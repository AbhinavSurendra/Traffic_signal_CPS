; benchmark generated from python API
(set-info :status unknown)
(declare-fun lower_0 () Real)
(declare-fun lower_1 () Real)
(declare-fun middle_0 () Real)
(declare-fun middle_1 () Real)
(declare-fun upper_0 () Real)
(declare-fun upper_1 () Real)
(declare-fun auxiliary_0 () Real)
(declare-fun auxiliary_1 () Real)
(assert
 (>= lower_0 0.0))
(assert
 (<= lower_0 15.0))
(assert
 (>= lower_1 0.0))
(assert
 (<= lower_1 15.0))
(assert
 (>= middle_0 0.0))
(assert
 (<= middle_0 15.0))
(assert
 (>= middle_1 0.0))
(assert
 (<= middle_1 15.0))
(assert
 (>= upper_0 0.0))
(assert
 (<= upper_0 15.0))
(assert
 (>= upper_1 0.0))
(assert
 (<= upper_1 15.0))
(assert
 (>= auxiliary_0 0.0))
(assert
 (<= auxiliary_0 15.0))
(assert
 (>= auxiliary_1 0.0))
(assert
 (<= auxiliary_1 15.0))
(assert
 (<= lower_0 middle_0))
(assert
 (<= middle_0 upper_0))
(assert
 (<= lower_1 middle_1))
(assert
 (<= middle_1 upper_1))
(assert
 (let ((?x185 (ite (<= middle_1 5.0) 2.0 (/ 8.0 5.0))))
(let ((?x183 (* (/ 2.0 5.0) middle_1)))
(let ((?x187 (ite (<= ?x183 ?x185) ?x183 ?x185)))
(let ((?x258 (* (/ 2.0 9.0) (- 15.0 middle_1))))
(let ((?x235 (ite (>= 2.0 ?x258) ?x258 2.0)))
(let ((?x255 (ite (>= 0.0 ?x235) 0.0 ?x235)))
(let ((?x180 (ite (<= middle_0 5.0) 2.0 (/ 8.0 5.0))))
(let ((?x176 (* (/ 2.0 5.0) middle_0)))
(let ((?x182 (ite (<= ?x176 ?x180) ?x176 ?x180)))
(let ((?x237 (ite (<= ?x182 ?x255) ?x182 ?x255)))
(let ((?x454 (- (+ middle_1 (* (/ 9.0 10.0) ?x237)) ?x187)))
(let ((?x215 (ite (<= ?x258 2.0) ?x258 2.0)))
(let ((?x214 (ite (<= ?x215 0.0) 0.0 ?x215)))
(let ((?x210 (ite (<= ?x182 ?x214) ?x182 ?x214)))
(or (and (distinct (- middle_0 ?x210) (- middle_0 ?x237)) true) (and (distinct (- (+ middle_1 (* (/ 9.0 10.0) ?x210)) ?x187) ?x454) true)))))))))))))))))
(check-sat)
