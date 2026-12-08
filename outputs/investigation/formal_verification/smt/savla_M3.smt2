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
 (let ((?x648 (ite (<= auxiliary_1 5.0) 2.0 (/ 8.0 5.0))))
(let ((?x646 (* (/ 2.0 5.0) auxiliary_1)))
(let ((?x645 (ite (<= ?x646 ?x648) ?x646 ?x648)))
(let ((?x1226 (* (/ 2.0 9.0) (- 15.0 auxiliary_1))))
(let ((?x1227 (ite (<= ?x1226 2.0) ?x1226 2.0)))
(let ((?x1215 (ite (<= ?x1227 0.0) 0.0 ?x1227)))
(let ((?x202 (ite (<= upper_0 5.0) 2.0 (/ 8.0 5.0))))
(let ((?x753 (* (/ 2.0 5.0) auxiliary_0)))
(let ((?x666 (ite (<= ?x753 ?x202) ?x753 ?x202)))
(let ((?x826 (- (+ auxiliary_1 (* (/ 9.0 10.0) (ite (<= ?x666 ?x1215) ?x666 ?x1215))) ?x645)))
(let ((?x508 (ite (<= lower_0 5.0) 2.0 (/ 8.0 5.0))))
(let ((?x1292 (ite (<= ?x753 ?x508) ?x753 ?x508)))
(let ((?x665 (- (+ auxiliary_1 (* (/ 9.0 10.0) (ite (<= ?x1292 ?x1215) ?x1292 ?x1215))) ?x645)))
(let ((?x1043 (ite (<= auxiliary_0 5.0) 2.0 (/ 8.0 5.0))))
(let ((?x673 (ite (<= ?x753 ?x1043) ?x753 ?x1043)))
(let ((?x1291 (- auxiliary_0 (ite (<= ?x673 ?x1215) ?x673 ?x1215))))
(or (< ?x1291 ?x1291) (< ?x665 ?x826)))))))))))))))))))
(check-sat)
