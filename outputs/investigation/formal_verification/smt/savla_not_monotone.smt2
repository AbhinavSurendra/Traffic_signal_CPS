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
 (let ((?x1251 (ite (<= upper_1 5.0) 2.0 (/ 8.0 5.0))))
(let ((?x534 (* (/ 2.0 5.0) upper_1)))
(let ((?x543 (ite (<= ?x534 ?x1251) ?x534 ?x1251)))
(let ((?x824 (* (/ 2.0 9.0) (- 15.0 upper_1))))
(let ((?x443 (ite (>= 2.0 ?x824) ?x824 2.0)))
(let ((?x353 (ite (>= 0.0 ?x443) 0.0 ?x443)))
(let ((?x202 (ite (<= upper_0 5.0) 2.0 (/ 8.0 5.0))))
(let ((?x1188 (* (/ 2.0 5.0) upper_0)))
(let ((?x928 (ite (<= ?x1188 ?x202) ?x1188 ?x202)))
(let ((?x381 (ite (<= ?x928 ?x353) ?x928 ?x353)))
(let ((?x1175 (ite (<= lower_1 5.0) 2.0 (/ 8.0 5.0))))
(let ((?x223 (* (/ 2.0 5.0) lower_1)))
(let ((?x973 (ite (<= ?x223 ?x1175) ?x223 ?x1175)))
(let ((?x452 (* (/ 2.0 9.0) (- 15.0 lower_1))))
(let ((?x399 (ite (>= 2.0 ?x452) ?x452 2.0)))
(let ((?x300 (ite (>= 0.0 ?x399) 0.0 ?x399)))
(let ((?x508 (ite (<= lower_0 5.0) 2.0 (/ 8.0 5.0))))
(let ((?x371 (* (/ 2.0 5.0) lower_0)))
(let ((?x206 (ite (<= ?x371 ?x508) ?x371 ?x508)))
(let ((?x336 (ite (<= ?x206 ?x300) ?x206 ?x300)))
(let (($x87 (> (- (+ lower_1 (* (/ 9.0 10.0) ?x336)) ?x973) (- (+ upper_1 (* (/ 9.0 10.0) ?x381)) ?x543))))
(or (> (- lower_0 ?x336) (- upper_0 ?x381)) $x87)))))))))))))))))))))))
(check-sat)
