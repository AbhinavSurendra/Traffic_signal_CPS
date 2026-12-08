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
(let ((?x911 (ite (<= ?x824 2.0) ?x824 2.0)))
(let ((?x814 (ite (<= ?x911 0.0) 0.0 ?x911)))
(let ((?x1043 (ite (<= auxiliary_0 5.0) 2.0 (/ 8.0 5.0))))
(let ((?x1188 (* (/ 2.0 5.0) upper_0)))
(let ((?x994 (ite (<= ?x1188 ?x1043) ?x1188 ?x1043)))
(let ((?x1228 (- (+ upper_1 (* (/ 9.0 10.0) (ite (<= ?x994 ?x814) ?x994 ?x814))) ?x543)))
(let ((?x1175 (ite (<= lower_1 5.0) 2.0 (/ 8.0 5.0))))
(let ((?x223 (* (/ 2.0 5.0) lower_1)))
(let ((?x973 (ite (<= ?x223 ?x1175) ?x223 ?x1175)))
(let ((?x452 (* (/ 2.0 9.0) (- 15.0 lower_1))))
(let ((?x480 (ite (<= ?x452 2.0) ?x452 2.0)))
(let ((?x478 (ite (<= ?x480 0.0) 0.0 ?x480)))
(let ((?x371 (* (/ 2.0 5.0) lower_0)))
(let ((?x1037 (ite (<= ?x371 ?x1043) ?x371 ?x1043)))
(let ((?x1001 (- (+ lower_1 (* (/ 9.0 10.0) (ite (<= ?x1037 ?x478) ?x1037 ?x478))) ?x973)))
(let ((?x202 (ite (<= upper_0 5.0) 2.0 (/ 8.0 5.0))))
(let ((?x928 (ite (<= ?x1188 ?x202) ?x1188 ?x202)))
(let ((?x590 (- upper_0 (ite (<= ?x928 ?x814) ?x928 ?x814))))
(let ((?x508 (ite (<= lower_0 5.0) 2.0 (/ 8.0 5.0))))
(let ((?x206 (ite (<= ?x371 ?x508) ?x371 ?x508)))
(let ((?x810 (- lower_0 (ite (<= ?x206 ?x478) ?x206 ?x478))))
(or (> ?x810 ?x590) (> ?x1001 ?x1228))))))))))))))))))))))))))))
(check-sat)
