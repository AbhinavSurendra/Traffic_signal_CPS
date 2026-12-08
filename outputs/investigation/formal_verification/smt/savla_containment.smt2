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
(let ((?x508 (ite (<= lower_0 5.0) 2.0 (/ 8.0 5.0))))
(let ((?x1188 (* (/ 2.0 5.0) upper_0)))
(let ((?x927 (ite (<= ?x1188 ?x508) ?x1188 ?x508)))
(let ((?x842 (- (+ upper_1 (* (/ 9.0 10.0) (ite (<= ?x927 ?x814) ?x927 ?x814))) ?x543)))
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
(let ((?x1175 (ite (<= lower_1 5.0) 2.0 (/ 8.0 5.0))))
(let ((?x223 (* (/ 2.0 5.0) lower_1)))
(let ((?x973 (ite (<= ?x223 ?x1175) ?x223 ?x1175)))
(let ((?x452 (* (/ 2.0 9.0) (- 15.0 lower_1))))
(let ((?x480 (ite (<= ?x452 2.0) ?x452 2.0)))
(let ((?x478 (ite (<= ?x480 0.0) 0.0 ?x480)))
(let ((?x202 (ite (<= upper_0 5.0) 2.0 (/ 8.0 5.0))))
(let ((?x371 (* (/ 2.0 5.0) lower_0)))
(let ((?x843 (ite (<= ?x371 ?x202) ?x371 ?x202)))
(let ((?x974 (- (+ lower_1 (* (/ 9.0 10.0) (ite (<= ?x843 ?x478) ?x843 ?x478))) ?x973)))
(let ((?x928 (ite (<= ?x1188 ?x202) ?x1188 ?x202)))
(let ((?x590 (- upper_0 (ite (<= ?x928 ?x814) ?x928 ?x814))))
(let ((?x217 (- middle_0 ?x237)))
(let ((?x206 (ite (<= ?x371 ?x508) ?x371 ?x508)))
(let ((?x810 (- lower_0 (ite (<= ?x206 ?x478) ?x206 ?x478))))
(or (or (> ?x810 ?x217) (> ?x217 ?x590)) (or (> ?x974 ?x454) (> ?x454 ?x842))))))))))))))))))))))))))))))))))))))))
(check-sat)
